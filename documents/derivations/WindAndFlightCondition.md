# Wind, turbulence and the flight condition

**Serves:** the air as a vehicle meets it. Given an altitude, the mean wind and
the strength and size of the turbulence there. Given a random stream, turbulence
with the right statistics for any step length. Given a position, a velocity and
the wind, the airspeed, Mach number, dynamic pressure and incidence angles.
**Builds on:** `PlanetaryAtmospheres.md` (local axes, the air that turns with
the planet, the state of the air) and `NumericalFoundations.md` section 7.3
(tables of fixed capacity). **Modules:** Rust
`Cosmos/Rust/cosmos_numerical/src/random/{mod,philox}.rs`,
`Cosmos/Rust/cosmos_atmosphere/src/{wind,flight_condition}.rs`, C++
`Cosmos/Source/Numerical/Random/Philox.h`,
`Cosmos/Source/Atmosphere/{Wind,FlightCondition}.h`, golden vectors
`Cosmos/Rust/golden/wind_*.tsv`.

**The property everything rests on.** Dryden turbulence, met at a given
airspeed, is a Gaussian Markov process with two states for each axis. Such a
process has an exact one-step law, a transition matrix and a covariance, both in
closed form. So the samples have the right statistics for every step length, and
no step has to be small. The random numbers behind them are a function of (seed,
trajectory, step, channel) and not of what was drawn before, so any machine can
compute any step in any order.

Page numbers are printed folios. *Measured* means computed with the Rust module,
by its tests or by a program that calls it. A *separate script* is an
independent implementation in Python (NumPy, SciPy) that shares no code with it.

## 0. What the sources say

| Short name | Source | What this note uses |
|---|---|---|
| **Salmon** | Salmon, Moraes, Dror and Shaw, *Parallel random numbers: as easy as 1, 2, 3*, SC 2011 | the generator, section 4.3; its known-answer vectors from the Random123 repository |
| **G08** | NASA/TM-2008-215633, *Terrestrial Environment (Climatic) Criteria Guidelines for Use in Aerospace Vehicle Development* | wind envelopes, ground wind, gusts, Dryden spectra, boundary-layer turbulence, tables of intensity and scale |
| **G93** | NASA TM-4511, the 1993 edition | the same tables, where G08 has a misprint |
| **DSNE** | SLS-SPEC-159 revision I, *Cross-Program Design Specification for Natural Environments*, October 2021 | ground wind at launch, discrete gusts aloft |
| **TM-4168** | Justus et al., NASA TM-4168, *New Atmospheric Turbulence Model for Shuttle Applications*, 1990 | the origin of the turbulence tables: a program listing with its data |
| **Leahy** | Leahy, *Discrete Gust Model for Launch Vehicle Assessments*, 2008 | the size of a gust for a given risk |
| **MG10** | NASA/TM-2014-217499, *Mars Global Reference Atmospheric Model 2010 Version: Users Guide* | a wind profile for Mars, a surface law |
| **MG01** | NASA/TM-2001-210961, *Mars-GRAM 2001: Users Guide* | the same run nine years earlier (section 3.6) |
| **MTED** | NASA/TM-2001-210935, *Mars Transportation Environment Definition Document* | surface winds on Mars |
| **TM-108509** | *Mars-GRAM version 3.34: Programmer's Guide*, 1996 | what its perturbations are (section 10) |
| **Zipfel** | *Modeling and Simulation of Aerospace Vehicle Dynamics*, 2000 | wind (10.139), turbulence (10.140)–(10.143), incidence angles (3.20), (3.21) |

Where they differ:

| Subject | One says | Another says | Here |
|---|---|---|---|
| Wind direction | Zipfel p. 466 and all of NASA: the direction the wind comes *from*, clockwise from north | – | the same |
| Severe turbulence at 1 and 2 km | TM-4168 and DSNE: 3.90 and 4.35 m/s horizontal | G93 and G08: 5.70 and 5.80 m/s | the first pair (section 5.9) |
| Scale length aloft | Zipfel p. 469: 150 m at every altitude above about 200 m | G08 Table 2-71: 832 m at 1 km, 1.23 km at 10 km, 5 km at 18 km | G08. The intensities differ too, and the pair belongs together (section 7) |
| Peak wind of 17.7 m/s at 18.3 m for launch | DSNE p. 60: the 99th percentile in the windiest hour of the windiest month | DSNE p. 349: the 95th percentile for an exposure of one hour | the number. Neither page says how the two agree |
| Wind of the same run on Mars, 40 to 50 km | MG10: 86 to 89 m/s from the east | MG01: 100 to 130 m/s | MG10, the later version (section 3.6) |
| Turbulence below 18.3 m | G08 p. 2-111: constant | G08 Table 2-70 and DSNE Table 3.5.8-1: the power law goes on to 10 m | constant |
| Spectrum | Zipfel (10.143): two-sided in angular frequency | G08 (2.105), (2.106): one-sided in wave number | one-sided in wave number |
| Components | Zipfel: one, in the load factor plane | G08: three | three, for any direction of flight (section 5.7) |
| Near the ground, sigma_u = 2.5 u* belongs to the axis along | G08 p. 2-112: the horizontal part of the relative wind | DSNE p. 58: the mean wind | the mean wind (section 5.7) |

MIL-F-8785C was not obtained. Nothing here is taken from it.

## 1. Symbols

| Symbol | Meaning | Unit | Code name |
|---|---|---|---|
| W | speed of the mean wind | m/s | `speed` |
| psi | direction the mean wind comes from, clockwise from north | rad | `direction` |
| E, N, U | local east, north and up | – | rows of `east_north_up` |
| h, h_g | altitude; altitude of the ground | m | `altitude`, `ground_altitude` |
| z | height above the ground, h − h_g | m | `height` |
| z0 | roughness length | m | `roughness_length` |
| u* | friction velocity, sqrt(surface stress / density) | m/s | `friction_velocity` |
| kappa | von Karman's constant, 0.4 | – | `VON_KARMAN_CONSTANT` |
| v_g, A | speed of a gust; its value on the plateau | m/s | `speed`, `amplitude` |
| delta, b | length of each edge of a gust; length of its plateau | m | `edge_length`, `plateau_length` |
| sigma_i, L_i | standard deviation and scale length of turbulence on axis i | m/s, m | `standard_deviations`, `scale_lengths` |
| V | speed of the vehicle relative to the *mean* air | m/s | – |
| s, a | path in scale lengths, integral of V dt / L; its increase in a step, V dt / L | – | `path_length / scale_length` |
| xi, zeta | unit turbulence of the longitudinal and the transverse kind | – | – |
| z1, z2 | the two states of an axis, each a vector over the axes | – | `first`, `second` |
| P, F, Q | covariance of (z1, z2); transition matrix and noise covariance of a step | – | – |
| eta1, eta2, ... | independent standard normal numbers | – | `normals` |
| B | Brownian motion in s: the variance of an increment is ds | – | – |
| f, g | correlation of the components along and across a separation | – | – |
| n | unit vector of the vehicle's velocity relative to the mean air | – | `path_direction` |
| Omega_w | wave number along the path | rad/m | – |
| v, r | inertial velocity and position of the vehicle | m/s, m | `velocity`, `position` |
| q, M, a_s | dynamic pressure, Mach number, speed of sound | Pa, –, m/s | `dynamic_pressure`, `mach`, `speed_of_sound` |
| alpha, beta | angle of attack, sideslip | rad | `angle_of_attack`, `sideslip` |

## 2. Random numbers from a counter

### 2.1 The generator

Philox4x32-10 maps a counter of four 32-bit words to four random words, under a
key of two words (Salmon, section 4.3). With `hi` and `lo` for the upper and
lower 32 bits of a 64-bit product, a round of `(x0, x1, x2, x3)` with key
`(k0, k1)` is

```text
x0' = hi(m0 x2) XOR x1 XOR k0               m0 = 0xCD9E8D57
x1' = lo(m0 x2)
x2' = hi(m1 x0) XOR x3 XOR k1               m1 = 0xD2511F53
x3' = lo(m1 x0)
```

There are ten rounds. After each round but the last the key grows by the Weyl
constants, modulo 2^32: `k0 += 0x9E3779B9` (golden ratio) and `k1 += 0xBB67AE85`
(sqrt 3 − 1).

The paper gives the two multipliers, the swap and the 64-bit constants. It does
not say which multiplier goes with which pair of words, nor write the 32-bit
constants. The published vectors settle both: of the four ways to pair the
multipliers and the increments, only the one above reproduces all six vectors
for 7 and 10 rounds (separate script).

**A round is a bijection.** m0 and m1 are odd, so they have inverses modulo
2^32, and `x2 = m0^-1 x1'` and `x0 = m1^-1 x3'`. Then
`x1 = x0' XOR hi(m0 x2) XOR k0`, and `x3` likewise. Therefore two different
counters never give the same four words under one key.

### 2.2 Which word means what

```text
key     = (seed mod 2^32, floor(seed / 2^32))
counter = (block, channel, step, trajectory)
```

`block` counts groups of four words where one step needs more than four.
`channel` separates uses: turbulence, engine dispersions, sensors. By the
bijection, no two of these draws are ever the same four words. There is no
stored state, so nothing depends on the order in which a CPU or a GPU works.

### 2.3 Uniform numbers

```text
u = (w + 1/2) / 2^32
```

is the centre of one of 2^32 equal cells. Its mean is exactly 1/2 and its
variance `(1 - 2^-64)/12`. It is never 0, so its logarithm is finite. In double
precision it is never 1. In single precision it can round to 1, whose logarithm,
zero, is harmless below.

The expression is evaluated in double precision and then rounded, so both
precisions draw the same number.

### 2.4 Normal numbers

Let X, Y be independent standard normal numbers. Their joint density is
`exp(-r^2/2)/(2 pi)` with `r^2 = X^2 + Y^2`. In polar coordinates the angle is
uniform, and `P(r > R) = exp(-R^2/2)`. For uniform `u1` set
`R = sqrt(-2 ln u1)`: then `P(R > R0) = P(u1 < exp(-R0^2/2)) = exp(-R0^2/2)`,
the right law. Hence (Box and Muller)

```text
eta1 = sqrt(-2 ln u1) cos(2 pi u2)
eta2 = sqrt(-2 ln u1) sin(2 pi u2)
```

Four words give four normal numbers: `(eta1, eta2)` from the first two uniform
numbers and `(eta3, eta4)` from the last two.

The largest value possible is `sqrt(66 ln 2) = 6.764`. The part of the normal
law beyond it, 1.3e-11, is missing.

The words are the same bits on every machine. The normal numbers are not: they
differ by a few units in the last place, because a logarithm and a cosine are
rounded differently by different libraries.

## 3. The mean wind

### 3.1 Direction and components

A wind has a speed and the direction it comes from. A west wind has
psi = 270 degrees and carries air to the east. In local axes the velocity of the
air relative to the turning planet is

```text
w = (-W sin psi, -W cos psi, 0)            east, north, up
W = hypot(w_E, w_N),   psi = atan2(-w_E, -w_N)
```

This is Zipfel's vector of p. 466 in east-north-up order.

**Assumption W1.** The mean wind is horizontal.

`east_north_up` of a geodetic position has E, N and U as rows, in the components
of the position it was made from. Made from an inertial position, its transpose
takes local components to inertial ones:

```text
w_I = E^T w
```

No time enters, because the frame's longitude is measured from the inertial x
axis.

### 3.2 The table

A profile is W and psi at increasing altitudes, 32 at most, each linear between
them and constant beyond them. Above the last altitude that is a guess.
`last_altitude` tells a caller where it begins.

Directions are angles, so the table must turn the short way. The constructor
stores a continued angle:

```text
turn        = psi_(i+1) - psi_i,  less 2 pi floor(turn / 2 pi + 1/2)
psi~_(i+1)  = psi~_i + turn,      turn in [-pi, pi)
```

From 350 to 10 degrees the wind then passes through north. The direction given
back is continuous along the table and not reduced to one turn.

A direction must lie in [−2 pi, 2 pi]. A larger number is an angle in degrees
and is refused.

### 3.3 The surface layer

**Assumption W2.** Near flat ground of uniform roughness the stress does not
change with height, and buoyancy does nothing. In a strong wind that is so: the
term for the stability of the air in G08 Eq. (2.8) vanishes there (p. 2-19).

The stress is `rho u*^2`. Away from the roughness the only velocity is u* and
the only length is z, so `dU/dz = u* / (kappa z)` by dimensions. Integrating
from the height z0 at which U vanishes,

```text
U(z) = (u* / kappa) ln(z / z0),   zero below z0
U(z) = U_r ln(z / z0) / ln(z_r / z0),     u* = kappa U_r / ln(z_r / z0)
```

G08 Eq. (2.119) is this law at 18.3 m, with kappa = 0.4. G08 Table 2-21,
p. 2-19, gives z0: 1e-3 to 1e-2 m for mown grass, 0.1 to 0.3 m for palmetto,
1e-4 to 1e-3 m for sand. MG10 Eqs. (9) to (11), p. 6, uses the same law on Mars
below 5 m, with z0 = 0.01 m, or 0.0001 m over ice.

### 3.4 Ground wind at Kennedy Space Center

NASA's design wind starts from the *peak* wind at 18.3 m (60 ft), `u_r`, in m/s
(DSNE pp. 56–57; G08 Eqs. 2.1, 2.2, 2.16 to 2.18):

```text
peak(z) = u_r (z / 18.3)^k,       k  = 1.6 u_r^(-3/4)
G(z)    = 1 + (18.3 / z)^p / g0,  p  = 0.283 - 0.435 exp(-0.2 u_r)
                                  g0 = 1.98  - 1.887 exp(-0.2 u_r)
mean(z) = peak(z) / G(z)
```

G is the gust factor for a mean over ten minutes. The number 1.6 is the mean of
the fitted constant plus three standard deviations, 0.52 + 3 (0.36). The mean
wind is the one to which turbulence is added. The peak already contains it.

For launch `u_r = 17.7 m/s`, the 99th percentile of the hourly peak in the
windiest hour of the windiest month (DSNE p. 60). The laws hold from 10 to
270 m. The peak profile holds for `u_r > 2 m/s` (G08 p. 2-6), the gust factor
for `u_r >= 4 m/s` (G08 p. 2-23), so the pair for `u_r >= 4 m/s`. The narrower
limit has a reason that the formula shows: p changes sign at
`5 ln(0.435/0.283) = 2.15 m/s`, and below it gusts would grow with height
relative to the mean. Peak and mean both go to zero at the ground.

G is fitted at Kennedy. For other sites G08 p. 2-23 takes 1.4 at every height.

### 3.5 From the ground to the table

G08 section 2.4.5.3, p. 2-138, joins the two. With `z_s = 150 m`, `z_c = 300 m`,
and the first altitude of the table h_1:

```text
W = U(z)                                            z <= z_s
W = U(z_s)                                          z_s < z <= z_c
W = U(z_s) + (W_1 - U(z_s)) (h - h_g - z_c) / (h_1 - h_g - z_c)
                                                    z > z_c and h < h_1
W = table                                           h >= h_1
```

It is continuous, with corners. The direction below h_1 is that of the table's
first entry. DSNE p. 62 holds it constant below its lowest measurement too. G08
Eqs. (2.125), (2.126) add a random turn with height, which is not modelled.

Outside Florida the two heights are this library's choice, not NASA's.

### 3.6 Two sourced profiles

**Kennedy Space Center.** G08 Table 2-72, p. 2-123, steady-state *scalar* wind
speed in m/s. The value is not exceeded for that percentage of the time in the
windiest month at that altitude. NASA interpolates linearly. (G93 Table 2-49,
p. 2-48, has the same numbers.)

| km | 1 | 6 | 11 | 12 | 13 | 20 | 23 | 40 | 50 | 58 | 60 | 75 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 % | 8 | 23 | 43 | 45 | 43 | 7 | 7 | 43 | 75 | 85 | 85 | 15 | 15 |
| 75 % | 13 | 31 | 55 | 57 | 56 | 12 | 12 | 57 | 83 | 96 | 96 | 22 | 22 |
| 90 % | 16 | 39 | 66 | 68 | 67 | 17 | 17 | 70 | 91 | 106 | 106 | 28 | 28 |
| 95 % | 19 | 44 | 73 | 75 | 74 | 20 | 20 | 78 | 95 | 112 | 112 | 30 | 30 |
| 99 % | 24 | 52 | 88 | 92 | 86 | 25 | 25 | 88 | 104 | 123 | 123 | 37 | 37 |

It is an envelope over altitudes and months: no day has all of it at once. It
has no direction, so the direction is an argument. G93 p. 2-47 says that the
strong winds there are mostly winter westerlies.

No design envelope for the Texas coast was found in the sources read.

**Mars.** MG10 Appendix C, pp. 39–46: the mean wind of the program's reference
run. Eastward and northward components in m/s:

| km | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 |
|---|---|---|---|---|---|---|---|---|---|---|
| E | 2.8 | 2.5 | −16.4 | −19.7 | −30.6 | −42.1 | −60.3 | −84.4 | −89.0 | −86.7 |
| N | −7.9 | 3.0 | 9.5 | 10.8 | 8.2 | 9.5 | −4.5 | −14.5 | −9.0 | −12.8 |

| km | 50 | 55 | 60 | 65 | 70 | 75 | 80 | 85 | 90 |
|---|---|---|---|---|---|---|---|---|---|
| E | −86.4 | −68.2 | −45.7 | −29.4 | −48.9 | −47.9 | −10.7 | 7.9 | 8.6 |
| N | 12.2 | −1.9 | −12.5 | −23.0 | −39.0 | −19.0 | −10.3 | −7.9 | −12.5 |

The run starts near Viking 1 (22.98 N, 48.47 W at 0 km) at Ls = 97 degrees, dust
optical depth 0.3, 16 h local time, and moves 0.5 degrees north, 0.5 degrees
west and 500 s on with every 5 km. Altitude is above the MOLA areoid. The ground
there is at −3.6 km.

MG01 Appendix C, pp. 35–39, prints the same run from the version of 2001. The
two agree to 0.1 m/s from 5 to 35 km and from 55 to 75 km. At 40, 45 and 50 km
the older eastward wind is −99.5, −130.0 and −130.1 m/s, up to 44 m/s stronger,
and at 80 km it has the other sign. The difference is a measure of how well such
a wind is known.

This is one output of a model, a mean and not a percentile. It is an example of
the size of the wind, not a design case. A set with bounds, up to 48 km, is the
design wind of InSight in `MarsAtmosphere.md`, section 6. It returns the same
`WindProfile`. Its mean at 40 to 48 km is 75 to 82 m/s from the east, at another
season and latitude: near the 86 to 89 m/s of MG10 and far from the 130 of MG01.

Winds at the surface of Mars: MTED p. 3-10 gives about 2 m/s at night and 6 to
8 m/s by day at the Viking landers, 20 to 30 m/s from models over steep ground,
and p. 3-16 up to 30 to 40 m/s downslope at night. They enter through the
logarithmic law.

## 4. The discrete gust

### 4.1 Shape

With d the distance into the gust,

```text
v_g = 0                                             d <= 0
v_g = (A/2) [1 - cos(pi d / delta)]                 0 < d < delta
v_g = A                                             delta <= d <= delta + b
v_g = (A/2) [1 - cos(pi (2 delta + b - d)/delta)]   delta + b < d < 2 delta + b
v_g = 0                                             d >= 2 delta + b
```

With b = 0 it is the pure one-minus-cosine gust of half-width delta (DSNE p. 63;
G08 Eq. 2.77). With delta = 30 m and `2 delta + b` between 60 and 300 m it is
NASA's quasi-square gust (G08 Eqs. 2.73, 2.74, p. 2-77).

The slope on the leading edge is `(pi A / 2 delta) sin(pi d / delta)`. It is
zero at both ends of the edge, so v_g is continuously differentiable everywhere.
Its greatest value is `pi A / (2 delta)`. The gust is symmetric about its middle
and its area is `A (delta + b)`.

The distance is along the path. A gust meant to act at an altitude takes the
altitude instead, as NASA does for a vehicle that climbs steeply.

### 4.2 Amplitude

**By altitude.** NASA's quasi-square gust with one percent risk (G08 p. 2-77),
in m/s with the height H of its base in m:

```text
A = 6                          H < 300
A = 6 + 3 (H - 300)/700        300 <= H <= 1000
A = 9                          H > 1000
```

Combined with a design wind shear it is multiplied by 0.85 (G08 p. 2-138).

**From turbulence.** A one-minus-cosine gust of half-width delta is the
excursion of continuous turbulence over that distance (Leahy). Take a stationary
Gaussian velocity with standard deviation sigma and correlation rho. Given that
it is zero where the gust starts, its value a distance delta further on is
normal with mean zero and variance `sigma^2 (1 - rho(delta)^2)`. So the
magnitude exceeded with a probability called risk is

```text
A = Phi^-1(1 - risk/2) sigma sqrt(1 - rho(delta)^2)
rho(delta) = exp(-delta/L)
```

with Phi the normal distribution function. `Phi^-1(0.995) = 2.575829303548901`
for one percent. This `rho` is Dryden's longitudinal correlation (section 5.2).
`1 - exp(-2 delta/L)` loses its digits for a short gust. With
`t = tanh(delta/L)` it equals `2t / (1 + t)`, which does not, and which no long
gust can overflow.

With the severe intensities and horizontal scales of section 5.9 this formula
gives DSNE Table 3.2.5-3, NASA's present design gusts, to the last printed
digit: 250 numbers from 1 to 90 km, worst difference 0.005 m/s (separate
script).

## 5. Continuous turbulence

### 5.1 A frozen field

**Assumption T1 (Taylor).** The turbulence does not change while the vehicle
crosses it. The velocity met at time t is that of the field at the point
reached, so the correlation in time is the correlation in space with distance
`r = V t`. It needs an airspeed large against sigma. On the pad V is the speed
of the mean wind, and the field blows past.

**Assumption T2.** The vehicle is a point. Waves shorter than it are not
averaged over its length.

**Assumption T3.** The field is Gaussian and locally homogeneous: sigma and L
change little within one L.

### 5.2 Two correlations

Let f(r) be the correlation of the velocity component along the separation, and
g(r) that of a component across it. For isotropic turbulence the tensor is

```text
R_ij(r) = sigma^2 [ g delta_ij + (f - g) r_i r_j / r^2 ]
```

Air at these speeds is incompressible, so `sum_i dR_ij/dr_i = 0`. With
`phi = (f - g)/r^2`,

```text
sum_i d/dr_i [g delta_ij + phi r_i r_j] = r_j [ g'/r + r phi' + 4 phi ] = 0
r phi' = (f' - g')/r - 2 (f - g)/r^2
=>  f'/r + 2 (f - g)/r^2 = 0   =>   g = f + (r/2) f'
```

Dryden's model is `f = exp(-r/L)`. Then

```text
f(r) = exp(-r/L),        g(r) = (1 - r/(2L)) exp(-r/L)
```

g is negative beyond 2L: what goes up comes down. The integral of f is L and
that of g is L/2.

### 5.3 Spectra

One-sided in the wave number `Omega_w`, so that the integral from zero to
infinity is sigma²:

```text
Phi(Omega_w) = (2 sigma^2/pi) int_0^inf R(r) cos(Omega_w r) dr
int_0^inf   e^(-r/L) cos(Omega_w r) dr = L / (1 + nu^2)      nu = L Omega_w
int_0^inf r e^(-r/L) cos(Omega_w r) dr = L^2 (1 - nu^2)/(1 + nu^2)^2

Phi_long  = sigma^2 (2L/pi) 1/(1 + nu^2)
Phi_trans = (2 sigma^2 L/pi) [2(1 + nu^2) - (1 - nu^2)] / [2 (1 + nu^2)^2]
          = sigma^2 (L/pi) (1 + 3 nu^2)/(1 + nu^2)^2
```

These are G08 Eqs. (2.105), (2.106), p. 2-107. At the frequency
`omega = V Omega_w` the density is `Phi(omega/V)/V`. Zipfel (10.143) is half the
transverse one, taken over both signs of omega.

### 5.4 The linear stochastic differential equation

Measure the path in scale lengths, `ds = V dt / L`, and let B be a Brownian
motion in s. A filter H driven by its unit white noise, whose two-sided density
is `1/(2 pi)`, has density `|H|^2/(2 pi)`. For unit variance that must be half
the one-sided densities above, so

```text
|H_long|^2  = 2/(1 + nu^2)                  H_long  = sqrt 2 / (1 + p)
|H_trans|^2 = (1 + 3 nu^2)/(1 + nu^2)^2     H_trans = (1 + sqrt3 p)/(1 + p)^2
```

with p the derivative with respect to s. Two states serve both:

```text
dz1 = -z1 ds + sqrt2 dB                     z1 = sqrt2 /(1 + p)   dB/ds
dz2 = (z1 - z2) ds                          z2 = sqrt2 /(1 + p)^2 dB/ds
```

Since `1 + sqrt3 p = sqrt3 (1 + p) + (1 - sqrt3)`,

```text
xi   = z1
zeta = [ sqrt3 z1 + (1 - sqrt3) z2 ] / sqrt2
```

**Stationary covariance.** Setting the derivatives of the second moments to
zero:

```text
0 = -2 P11 + 2            P11 = 1
0 = P11 - 2 P12           P12 = 1/2
0 = 2 P12 - 2 P22         P22 = 1/2
```

so `var xi = 1` and
`var zeta = [3 + sqrt3 (1 - sqrt3) + (1 - sqrt3)^2/2]/2`
`= [3 + sqrt3 - 3 + 2 - sqrt3]/2 = 1`.

### 5.5 The exact step

The drift matrix is `-1 + N` with `N = [[0,0],[1,0]]` and `N^2 = 0`. Over a step
of length `a = V dt / L`,

```text
F(a) = exp(-a) [[1, 0],
                [a, 1]]
```

Check: `zeta` at s + a against `zeta` at s has covariance `C F P C^T` with
`C = (sqrt3, 1 - sqrt3)/sqrt2`:

```text
P C^T   = [ (1 + sqrt3)/2, 1/2 ] / sqrt2
C F     = exp(-a) [ sqrt3 + (1 - sqrt3) a, 1 - sqrt3 ] / sqrt2
product = (exp(-a)/4) [ (sqrt3 + (1 - sqrt3) a)(1 + sqrt3) + 1 - sqrt3 ]
        = (exp(-a)/4) [ 4 - 2a ] = (1 - a/2) exp(-a) = g
```

The noise gathered in the step is Gaussian with covariance

```text
Q_ij = 2 int_0^a exp(-2s) s^(i+j-2) ds            i, j = 1, 2
Q11 = 1 - exp(-2a)
Q12 = 1/2 - (a + 1/2) exp(-2a)
Q22 = 1/2 - (a^2 + a + 1/2) exp(-2a)
```

which is also `P - F P F^T`. That identity is the whole point: a stationary
state stays stationary, exactly, whatever a is and however it changes from step
to step. With the Cholesky factor

```text
l11 = sqrt(Q11),   l21 = Q12/l11,   l22 = sqrt(Q22 - l21^2)
```

and two independent normal numbers eta1, eta2 for each axis:

```text
z1' = exp(-a) z1            + l11 eta1
z2' = exp(-a) (a z1 + z2)   + l21 eta1 + l22 eta2
```

A stationary start is `z1 = eta1`, `z2 = (eta1 + eta2)/2`.

As a grows the factor tends to (1, 1/2, 1/2), which is that start.

**Its spectrum.** The samples of a component have the correlations
`exp(-|k| a)` and `(1 - |k| a/2) exp(-|k| a)` at a lag of k steps. The first
series sums to a closed form, and the second is the first plus `a/2` times its
derivative by a. Per sample and per radian of the phase theta from step to step,
over both signs and times 2 pi:

```text
longitudinal  S = sinh a / (cosh a - cos theta)
transverse    S + (a/2) (1 - cosh a cos theta) / (cosh a - cos theta)^2
```

These are the densities of section 5.3 folded about half the sampling rate, with
all the folds summed at once.

### 5.6 The covariance without cancellation

For a small step `Q11 = 2a`, `Q12 = a^2`, `Q22 = 2a^3/3` to leading order. The
closed forms subtract numbers near 1/2, so Q22 keeps no digits below a = 4e-6 in
double precision and a = 4e-3 in single, and such steps are ordinary: a = 0.0024
at 300 m/s, 10 ms and 1.23 km.

Substitute `t = 2s`, `x = 2a`. The integrals are lower incomplete gamma
functions:

```text
Q11 = gamma(1, x),   Q12 = gamma(2, x)/2,   Q22 = gamma(3, x)/4
gamma(3, x) = x^3 exp(-x) [ 1/3 + x/(3 4) + x^2/(3 4 5) + ... ]       x <= 1
gamma(3, x) = 2 - (x^2 + 2x + 2) exp(-x)                              x > 1
gamma(2, x) = [ gamma(3, x) + x^2 exp(-x) ] / 2
gamma(1, x) = gamma(2, x) + x exp(-x)
```

The recurrence comes from integrating by parts. Every term is positive, so
nothing cancels. Sixteen terms follow the `1/3`: the first one left out is 2e-18
of the sum at x = 1. Beyond x = 1 the subtraction costs a factor of 12.5 at
most. The products are formed as `x (x exp(-x))`, which stays zero for an
enormous x where `x^2` would overflow.

`Q22 - l21^2` tends to `2a^3/3 - a^3/2 = a^3/6`, a quarter of its larger term,
so it costs a factor of 4. Where `a^3` underflows, rounding could leave a
negative number, so the difference is not allowed below zero.

At a = 0 the step does nothing. That case is separate, because l21 would be 0/0.

### 5.7 Any direction of flight

The textbook has three filters: longitudinal, lateral, vertical. Its lateral
axis is horizontal and normal to the path. A rocket climbs vertically, where
that axis does not exist, and as the path passes near the vertical it swings
through half a turn, taking the gust with it. The following is this library's,
not from a source. It avoids the axis.

Keep one pair of states for each of three fixed axes, all with the same law, and
let n be the unit vector of the velocity relative to the mean air. The velocity
of the turbulence is

```text
u_i = sigma_i [ zeta_i + n_i sum_j n_j (xi_j - zeta_j) ]
```

that is, `xi` along the path and `zeta` across it.

*Proposition 1. Whatever n is, the three components are uncorrelated with
variances sigma_i².* Write `c = cov(xi, zeta)` on one axis:
`c = [sqrt3 + (1 - sqrt3)/2]/sqrt2 = (1 + sqrt3)/(2 sqrt2) = cos 15° = 0.96593`.
With `chi = xi - zeta`, `var chi = 2 - 2c` and `cov(zeta, chi) = c - 1`. For
axes i, k

```text
E[u_i u_k]/(sigma_i sigma_k)
  = delta_ik + n_i n_k [2 (c - 1) + (2 - 2c) sum_j n_j^2] = delta_ik
```

*Proposition 2. With one L for all axes, a straight path meets isotropic Dryden
turbulence.* The component along n is `sum_j n_j xi_j`, with correlation
`sum_j n_j^2 f = f`. A component along a unit m normal to n is
`sum_j m_j zeta_j`, with correlation g. Their covariance at any lag is
proportional to `sum_j n_j m_j = 0`. This is the tensor of section 5.2.

*Proposition 3. u depends on n through the products n_i n_j only, and a turn of
the path by the angle t changes a component by at most
`sqrt(2 - 2c) sigma_i sin t = 0.261 sigma_i sin t`, root mean square.* For two
directions n and m,

```text
change of u_i = sigma_i sum_j (n_i n_j - m_i m_j) chi_j
variance      = sigma_i^2 (2 - 2c) |row i of (n n^T - m m^T)|^2
```

The difference of two projectors on lines at the angle t has the eigenvalues sin
t, −sin t and 0, so no row is longer than sin t. Turning back changes nothing,
and a small turn changes little. In truth u at a point does not depend on where
the vehicle goes next: the change, 0.261 sigma at most, is the price of the
construction.

In level flight with `sigma = (sigma_u, sigma_v, sigma_w)` along the path,
across it and up, it is the textbook's model. With L different for the
horizontal axes and the vertical one, as in NASA's tables, Proposition 1 still
holds, since it concerns one instant. The correlations are then the tables' own
for flight along an axis, and for level flight in any direction where the two
horizontal L are equal. In other directions they lie between.

The axes are those of the mean wind: 1 along the way it blows,
`(-sin psi, -cos psi, 0)` in east, north, up; 2 across it,
`(cos psi, -sin psi, 0)`, which is up × 1; 3 up. DSNE p. 58 does the same. G08
p. 2-112 takes the horizontal part of the relative wind for the first axis,
which is the same thing for a vehicle on the pad and for one that lands into the
wind. Otherwise the mean wind is the better choice: the turbulence near the
ground is stronger along it because the shear of the mean wind feeds that
component. Above the boundary layer the horizontal axes are alike and the choice
has no effect on the statistics.

### 5.8 Standing still, and climbing

If the vehicle does not move relative to the mean air, a = 0 and the state
stays. Nothing divides by the airspeed. There n = 0 is used, so u is
`sigma zeta`.

As the vehicle climbs, sigma and L change. The states have unit variance and s
adds up `V dt / L` with the current L, so the variance is `sigma_i(h)^2` at
every altitude, with no transient. This is assumption T3 at work. A step uses
one L, so it should be short against the height over which L changes.

Between samples the law of the process is known but its value is not. Holding
the value over a step loses the waves shorter than about `2 V dt`.

### 5.9 Intensities and scale lengths on Earth

**From 1 to 200 km.** TM-4168, program listing pp. 26, 27: horizontal and
vertical sigma for moderate and severe turbulence and the two scale lengths. G08
Table 2-71, p. 2-117, and G93 Table 2-79b, p. 2-117, repeat them and add
*light*, one tenth of moderate. The values are means over the turbulence of that
class, where there is any. sigma in m/s, L in km, linear between altitudes:

| km | light h | light v | moderate h | moderate v | severe h | severe v | L_h | L_v |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.17 | 0.14 | 1.65 | 1.36 | 3.90 | 3.21 | 0.832 | 0.624 |
| 2 | 0.17 | 0.14 | 1.65 | 1.43 | 4.35 | 3.78 | 0.902 | 0.831 |
| 4 | 0.20 | 0.17 | 2.04 | 1.68 | 6.24 | 5.13 | 1.04 | 0.972 |
| 6 | 0.21 | 0.17 | 2.13 | 1.69 | 7.16 | 5.69 | 1.04 | 1.01 |
| 8 | 0.22 | 0.17 | 2.15 | 1.69 | 7.59 | 5.98 | 1.04 | 0.98 |
| 10 | 0.22 | 0.17 | 2.23 | 1.73 | 7.72 | 6.00 | 1.23 | 1.10 |
| 12 | 0.25 | 0.18 | 2.47 | 1.79 | 7.89 | 5.71 | 1.80 | 1.54 |
| 14 | 0.26 | 0.19 | 2.62 | 1.91 | 6.93 | 5.05 | 2.82 | 2.12 |
| 16 | 0.24 | 0.21 | 2.44 | 2.10 | 5.00 | 4.31 | 3.40 | 2.60 |
| 18 | 0.22 | 0.21 | 2.21 | 2.07 | 4.07 | 3.81 | 5.00 | 3.34 |
| 20 | 0.23 | 0.20 | 2.26 | 1.99 | 3.85 | 3.38 | 8.64 | 4.41 |
| 25 | 0.27 | 0.21 | 2.71 | 2.09 | 4.34 | 3.34 | 12.0 | 6.56 |
| 30 | 0.37 | 0.24 | 3.73 | 2.39 | 5.60 | 3.59 | 28.6 | 8.88 |
| 35 | 0.46 | 0.26 | 4.59 | 2.58 | 6.89 | 3.87 | 35.4 | 8.33 |
| 40 | 0.53 | 0.29 | 5.26 | 2.87 | 7.89 | 4.30 | 42.6 | 6.20 |
| 45 | 0.62 | 0.33 | 6.22 | 3.25 | 9.33 | 4.88 | 50.1 | 5.20 |
| 50 | 0.73 | 0.42 | 7.27 | 4.21 | 10.90 | 6.31 | 57.9 | 5.30 |
| 55 | 0.87 | 0.44 | 8.70 | 4.40 | 13.06 | 6.60 | 66.0 | 6.00 |
| 60 | 1.01 | 0.44 | 10.1 | 4.42 | 15.1 | 6.63 | 74.4 | 6.80 |
| 65 | 1.13 | 0.41 | 11.3 | 4.05 | 16.9 | 6.00 | 83.2 | 7.50 |
| 70 | 1.59 | 0.50 | 15.9 | 5.04 | 23.8 | 7.50 | 92.3 | 8.20 |
| 75 | 1.92 | 0.63 | 19.2 | 6.30 | 28.7 | 9.50 | 102 | 9.00 |
| 80 | 2.26 | 0.83 | 22.6 | 8.30 | 33.8 | 12.4 | 111 | 9.70 |
| 85 | 2.73 | 1.03 | 27.3 | 10.3 | 40.9 | 15.4 | 121 | 10.4 |
| 90 | 3.32 | 1.18 | 33.2 | 11.8 | 49.8 | 17.7 | 132 | 11.2 |
| 100 | 3.56 | 1.14 | 35.6 | 11.4 | 53.3 | 17.1 | 153 | 12.7 |
| 120 | 4.23 | 1.07 | 42.3 | 10.7 | 63.4 | 16.0 | 200 | 15.8 |
| 140 | 4.43 | 1.08 | 44.3 | 10.8 | 66.4 | 16.1 | 232 | 17.6 |
| 160 | 4.82 | 1.17 | 48.2 | 11.7 | 72.2 | 17.6 | 270 | 20.0 |
| 180 | 4.89 | 1.18 | 48.9 | 11.8 | 73.3 | 17.8 | 300 | 22.2 |
| 200 | 4.95 | 1.20 | 49.5 | 12.0 | 74.2 | 18.1 | 300 | 24.3 |

*Severe at 1 and 2 km.* Both guidelines print 5.70/4.67 and 5.80/4.75 m/s. The
original program has 3.90/3.21 and 4.35/3.78, and DSNE's gust table of 2021
implies 3.90 and 4.35 by the formula of section 4.2. With them the ratio of
severe to moderate runs smoothly, 2.4, 2.6, 3.1, 3.4. With the guidelines' it
starts at 3.5, 3.5. This library follows the origin and the current
specification. The guidelines' values are the more severe by up to 46 percent,
and a designer who wants them can pass them.

*What they are.* TM-4168 p. 7: up to about 20 km these are turbulence as usually
defined. Higher up they stand for gravity waves or for their breaking. The
severe values from 30 km up are 1.5 times the moderate ones by assumption (its
p. 6). The chance of meeting severe turbulence is 0.4 percent at 10 km (G08
Table 2-71).

*Scale lengths.* G08 p. 2-112 recommends 300 and 533 m for Dryden filters in
place of the 533 and 762 m of its *older* table 2-67, to bring the short waves
nearer to von Karman's spectrum. That advice is for the older table. The present
table pairs each sigma with its own L, and the pair is kept.

**Below 304.8 m (1000 ft).** G08 section 2.3.13.2, pp. 2-109 to 2-112. The
ground sets the turbulence, through the friction velocity. At 18.3 m

```text
(sigma_u, sigma_v, sigma_w) = (2.5, 1.91, 1.41) u*          (2.116)-(2.118)
(L_u, L_v, L_w)             = (31.5, 18.4, 10.0) m          (2.115)
```

along the wind, across it and up. At 304.8 m turbulence is isotropic, with L =
190 m and one sigma_top. Between, each is a power of height through both ends:

```text
sigma_i(z) = sigma_i(18.3) (z/18.3)^p_i
p_i = ln(sigma_top/sigma_i(18.3)) / ln(304.8/18.3)
L_i(z)     = L_i(18.3) (z/18.3)^q_i
q_i = ln(190/L_i(18.3)) / ln(304.8/18.3)
```

q = 0.639, 0.830, 1.047. Below 18.3 m both are constant.

Continuity asks for `sigma^2/L` to be the same on the three axes, since it sets
the density at short waves (2.121). The data satisfy that to 0.3 percent at 18.3
m and exactly at 304.8 m, so the power laws satisfy it to 0.3 percent at every
height between.

| Class | sigma_top, m/s | Source |
|---|---|---|
| severe | 3.95 | G08 Table 2-70, p. 2-116 |
| moderate | 1.37 | TM-4168's 1.25 at 0 km and 1.65 at 1 km, linear as in its program |
| light | 0.137 | *estimate*: one tenth of moderate, the ratio at every altitude of the table |

G08 finds sigma_top from the risk over a vehicle's life instead. With u* = 1.011
m/s and 3.95 m/s the formulas give G08 Table 2-70, its severe case, to 0.8
percent in sigma and 4.3 percent in L (separate script).

u* must be positive. With no wind at all the interpolation has no lower end. It
goes with the *mean* wind: the launch limit of section 3.4 is a mean of 11.6 m/s
at 18.3 m, which over palmetto with z0 = 0.2 m makes u* = 1.03 m/s.

**From 304.8 m to 1 km** the library joins the two linearly. In G08 Table 2-70
sigma jumps there, by 11 percent at 304.8 m and 30 percent at 762 m. A jump in
sigma would be a jump in the wind. The values at 304.8 m therefore stand
before the first row of the table above. That makes 32 altitudes, all that a
table holds.

### 5.10 Which model for which path

G08 section 2.3.15, pp. 2-116 to 2-118: within 30 degrees of the vertical design
with discrete gusts or gust spectra, within 30 degrees of the horizontal with
Dryden or von Karman turbulence, and between them with both, keeping the worse.
DSNE's gusts for vertical flight nevertheless come from the same sigma and L
(section 4.2). So this model may fly on an ascent for Monte Carlo work, but it
does not replace the discrete gust in a load case.

## 6. The flight condition

The air at r moves with the turning planet and with the wind, so

```text
v_rel = v - Omega x r - w_I                     inertial components
V = |v_rel|,   q = rho V^2 / 2,   M = V / a_s
Re = rho V D / mu,   Kn = lambda / D            D a reference length
```

with the density rho, the speed of sound a_s, the viscosity mu and the mean free
path lambda from `state_at_altitude` at the geodetic altitude. On Mars the
altitude comes from `Planet::mars().with_level_flattening()`. A caller that
already has the altitude passes it, and the geodetic problem is not solved
twice.

`w_I` is the whole wind: mean plus gust plus turbulence.

A vehicle at rest on the ground has `v = Omega x r`, so its airspeed is the wind
speed, and zero in a calm. One at rest in the inertial frame on the equator
meets 465 m/s.

**Incidence.** In body axes, x to the nose and z to the windward side, with
`(u, v, w)` the components of v_rel:

```text
alpha = atan2(w, u)                             0 when u = w = 0
beta  = asin(v / V) = atan2(v, hypot(u, w))
(u, v, w) = V (cos alpha cos beta, sin beta, sin alpha cos beta)
```

The first form of beta is the contract's and Zipfel's (3.21). It divides by V
and loses digits near 90 degrees. The second is equal to it, needs no airspeed
and is exact to rounding everywhere. alpha runs over the full circle, which a
vehicle that falls on its belly and lands on its tail needs.

At zero airspeed both angles are 0. For alpha that must be asked for:
`atan2(0, -0)` is pi, and a subtraction can leave -0. The second argument of
beta is a square root and never -0.

## 7. Comparisons

- **DSNE Table 3.2.5-3** (severe gusts, 25 altitudes by 10 half-widths): section
  4.2, worst difference 0.005 m/s. **Table 3.2.5-1** (moderate gusts, the same
  altitudes and half-widths) from the moderate column: worst 0.005 m/s too, over
  another 250 numbers (separate script). So DSNE's gusts confirm the horizontal
  intensities of both classes and the horizontal scale lengths from 1 to 90 km.
- **G08 Table 2-25**, p. 2-23 (gust factors from 10 to 152 m): 21 values at 4.63,
  9.27 and 12.90 m/s within 0.0015. In weak wind the terms in `exp(-0.2 u_r)`
  count, which the launch wind hardly feels.
- **DSNE Tables 3.2.1-1, 3.2.1-2** (launch, 10 to 270 m) and **3.1.3-1,
  3.1.3-2** (three pad cases, 10 to 150 m): the laws of section 3.4 give the 64
  numbers to 0.09 m/s. All are printed to one decimal, the reference speed too.
  With reference speeds inside that rounding, such as 24.175 for 24.2 m/s, the
  worst difference is 0.06 m/s, where the rounding of the numbers themselves
  explains 0.05 (separate script).
- **SciPy's estimate of the spectrum.** 2,097,152 steps of the Rust module, a
  level flight oblique to the axes with L = (1230, 1230, 1100) m and 307.5 m per
  step. Welch's estimate of each component, over the folded spectrum of the
  theory, in 2045 bins: mean ratio within 1.6 standard errors of 1, scatter 0.99
  to 1.02 times the one expected (measured).
- **Zipfel against NASA.** At 13 km his example has sigma = 1.5 m/s with L = 150
  m (Fig. 10.51). NASA's moderate case is 2.55 m/s with 2.3 km. At short waves
  the transverse density tends to `3 sigma^2/(pi L Omega_w^2)`, so what matters
  there is `sigma^2/L`: 0.015 m/s² for Zipfel, 0.0028 for moderate and 0.024 for
  severe turbulence. His small scale makes his mild turbulence rough: to a
  vehicle that answers to short waves only it lies between NASA's moderate and
  severe cases, nearer the severe.

## 8. Errors found in the sources

| Where | Printed | Should be | How it was settled |
|---|---|---|---|
| G08 Table 2-71, p. 2-117 | altitudes 12, 14, 18, 20, ..., 90, 95, 100 km | 12, 14, 16, 18, ..., 85, 90, 100 | G93 Table 2-79b, TM-4168, G08's own Table 2-62; DSNE's gust at 16 km needs the 5.00 m/s that G08 prints at 18 km. Used as printed, every row from 16 to 90 km sits one level too high |
| the same table | moderate turbulence at 2 km: probability 0.9790 | 0.0979 | the three classes sum to 1; TM-4168 |
| G08 Eq. (2.82), p. 2-80 | gust = 2.8 times the fractional standard deviation | its Table 2-63 was made with 2.7 | the 90 values from 1 to 16 km: worst difference 0.005 m/s with 2.7, 0.52 with 2.8 |
| G08 Table 2-67, p. 2-102, and p. 2-112 | 672 m beside 2500 ft | 762 m | the conversion; its Table 2-70 |
| Zipfel p. 470 | filter of gain `sigma sqrt((L/V)/(2 pi))` driven by "white Gaussian noise" | noise of density 1 per rad/s, correlation `2 pi delta(t)` | Eq. (10.143) integrates to sigma² over both signs of omega. Noise of unit intensity gives `sigma/sqrt(2 pi)`, 40 percent of what is meant |

## 9. Tests that follow from the mathematics

*Random numbers.*
1. The six published vectors, 7 and 10 rounds.
2. The rounds run backwards return the counter: the map is a bijection.
3. The layout of key and counter: the words, uniform and normal numbers of one
   draw, from a separate script.
4. The ends of the uniform map are finite in both precisions, and the largest
   normal number is 6.764.
5. Mean, variance, skewness, kurtosis and tail fractions of the normal numbers
   within 4 standard errors. No correlation between neighbouring steps, channels
   and trajectories.

*Mean wind.*
6. A west wind blows east, a north wind south. Speed and direction return from
   the components. In inertial axes at the equator and at 90 degrees longitude
   the vector is the one drawn by hand.
7. From 350 to 10 degrees through north; 180-degree turns; continuity.
8. The logarithmic law: zero at z0, the reference at z_r, `z dU/dz = u*/kappa`.
9. DSNE's launch winds at eleven heights.
10. The joined profile is continuous and takes the source's value in each layer.
11. The two sourced profiles at their own altitudes.

*Gust.*
12. Zero before and after, amplitude at the middle, slope zero at the four ends
    by difference quotients, area `A (delta + b)` by quadrature, greatest slope,
    symmetry.
13. DSNE Table 3.2.5-3 from sigma, L and one percent. The quantile 2.5758 by
    quadrature of the normal density.

*Turbulence.*
14. Stationarity without sampling: from the module's own step, F and the noise
    factor K satisfy `F P F^T + K K^T = P` from a = 1e-12 to 1e3.
15. The noise factor against quadrature of Q, and against its limits for small
    and large a.
16. Two steps make one: `F(a) F(b) = F(a+b)` and
    `Q(a+b) = F(b) Q(a) F(b)^T + Q(b)`.
17. Correlations f and g at any lag, for any direction, from F, P and the
    output. The three components are uncorrelated for any n.
18. The spectrum of the discrete filter is the folded continuous one: with
    `theta = omega dt`, the sum over all m of `Phi((theta + 2 pi m)/a)/a`. At
    low frequency and small a it is the continuous one.
19. Sampled: mean, variance, cross-correlation and lag-one correlation of many
    trajectories within 4 standard errors.
20. The variance stays sigma²(h) while L and sigma change from step to step.
21. At zero airspeed the state does not change. Reversing the direction changes
    nothing, and turning it by t changes a component by at most
    `0.261 sigma sin t`.
22. NASA's table values at their altitudes. G08 Table 2-70 to 1 percent in sigma
    and 4.5 percent in L. Continuity at 18.3, 304.8 and 1000 m. The isotropy
    condition at every height below 304.8 m.

*Flight condition.*
23. At rest on the ground: airspeed exactly zero at the equator, and the wind's
    at any latitude, on Earth and Mars. At rest in inertial space: 465 m/s.
24. A turn of the whole picture about the spin axis changes no scalar.
25. q, M, Re, Kn by their definitions, from published values of the air; Kn
    against `(16/5) sqrt(gamma/(2 pi)) M/Re`, the relation for hard spheres.
26. alpha and beta round trips over the sphere, the signs on the axes, zero
    airspeed with either sign of zero, beta against the arcsine.
27. All parts together: a climb at speed C through a mean wind W and turbulence
    has the mean square airspeed `C^2 + W^2 + sum sigma_i^2`, and the square
    scatters by `2 V sqrt(sum n_i^2 sigma_i^2)`.

*The C++ tests reach the same truths by other routes.*
28. The generator again with 16-bit halves. Kolmogorov's test of the uniform and
    normal laws, along steps and along trajectories, and the chi-square law of
    the six numbers of a step.
29. A balloon that drifts with the wind: its path from the radii of curvature of
    the ellipsoid, its velocity by differences, and then its airspeed is zero.
30. F and Q by Runge-Kutta from their differential equations.
31. The transfer function of the filter against the closed spectra of section
    5.5, to 1e-9 from theta = 1e-4 to pi.
32. An ensemble in 40,000 directions: the products of the velocities at the two
    ends of a path form the isotropic tensor. A fall from 90 km to the ground
    keeps the variance of every height.
33. `rho V^2/2 = gamma p M^2/2`. The two angles as two rotations. A fall on the
    belly has alpha = 90 degrees, and a wind from the side of +y positive beta.

*Golden vectors.* Seven tables from the C++ headers, 961 rows. They meet every
number that either language types out from a source.

## 10. What is not modelled

- **Turbulence on Mars.** No measured intensities or scale lengths for Dryden's
  model were found. DSNE section 3.10, *Mars Atmosphere and Surface Phase
  Specification*, says "Reserved". What Mars-GRAM perturbs has a vertical scale
  of 8 km, from the density profiles of the two Viking entries, and a horizontal
  scale taken from its Earth model times 1.5 (TM-108509, p. B-12): waves, not
  turbulence. So this module has no table for Mars. sigma and L are arguments
  that the user must justify. The filter itself does not know the planet.
- The turn of the wind with height near the ground, wind shear envelopes, and
  the synthetic profile that combines shear and gust (G08 section 2.4).
- Patches. Turbulence comes in layers with calm between. A class here is
  everywhere or nowhere, and its sigma is a mean over the patches, not their
  spread.
- The change of the turbulence with time where the vehicle is (section 5.1). One
  that hovers in a calm meets the same gust for as long as it stays.
- The length of the vehicle. One velocity acts on all of it. A gust that travels
  along a vehicle needs the wind at each station, which `OneMinusCosineGust`
  allows and the turbulence does not.
- Vertical mean wind, waves over mountains, thunderstorms, dust devils.
- Stratification in the surface layer. The logarithmic law is for strong wind.

## 11. What the code provides

```text
random::philox
  philox_4x32_10(counter, key)                            four words
random
  RandomStream { seed, trajectory, channel }
    .words(step, block)  .uniforms(step, block)  .standard_normals(step, block)

wind
  HorizontalWind { speed, direction }
    .velocity()  from_velocity(east, north)
  LogarithmicSurfaceLayer::new(U_r, z_r, z0)
    .mean_speed(z)  .friction_velocity()
  KennedySurfaceWind::new(u_r)
    .peak_speed(z)  .gust_factor(z)  .mean_speed(z)
  SurfaceLayer: one of these two                          .mean_speed(z)
  WindProfile::new(altitudes, speeds, directions)
  WindProfile::from_velocities(altitudes, east, north)
    .with_surface_layer(h_g, surface layer)
    .wind_at(altitude)  .last_altitude()
  kennedy_wind_envelope(percentile, direction)
  kennedy_launch_wind(percentile, direction, h_g)
  mars_gram_2010_wind()
  wind_axes(psi), local_to_inertial(geodetic, local)
  OneMinusCosineGust::new(A, start, delta, b)
    .speed(position)  .end()
  design_gust_speed(H)
  gust_speed_in_turbulence(sigma, L, delta, quantile)
  DrydenState::stationary(six normals)
    .advanced(V dt, scale lengths, six normals)
    .velocity(relative velocity, standard deviations)
  turbulence_normals(stream, step)                        six normals
  DrydenParameters::new(standard deviations, scale lengths)
  EarthTurbulence::new(severity, u*)                      .parameters_at(z)
  turbulence_velocity(mean wind, parameters, state, relative velocity)

flight_condition
  air_relative_velocity(planet, w_I, r, v)
  flight_condition(planet, atmosphere, w_I, r, v)
  flight_condition_at_altitude(planet, atmosphere, h, w_I, r, v)
    .reynolds_number(D)  .knudsen_number(D)
    .body_air_relative_velocity(attitude quaternion)
  aerodynamic_angles(v_rel in body axes), body_velocity(V, angles)
```

Constructors refuse, with a named error, numbers that are not finite, negative
speeds, directions beyond one turn, altitudes that do not increase, a surface
layer whose 300 m do not fit under the table, and lengths and friction
velocities that are not positive. Functions that a vehicle calls in flight never
fail: a number that is not one goes in and comes out.

**One step of a flight**, in this order. The geodetic position gives the
altitude and the local axes. The profile gives the mean wind.
`air_relative_velocity` with the mean wind alone, in local axes, gives n and V.
The turbulence follows from the present state, n, and sigma at this height, and
adds to the mean wind. The sum in inertial components goes to
`flight_condition`. Then the state advances by `V dt` with fresh normal numbers.
Within one step of a Runge-Kutta method the turbulence is held, so that the
method integrates a smooth function.

The six normal numbers of a step are the first six of
`standard_normals(step, 0)` and `standard_normals(step, 1)`: two for the axis
along the mean wind, two for the one across it, two for the vertical.

**One draw in full**, from a separate script, for a second implementation. Seed
0x0123456789ABCDEF, trajectory 7, channel 3, step 11:

| block | words | normal numbers |
|---|---|---|
| 0 | FCA5F771 1C085E36 7BA00836 39F3D969 | 0.12541678011823182, 0.10309538902802731, 0.17843304623299722, 1.193318452754647 |
| 1 | EA8796E4 68C9179C 2D8FA515 4B4E9595 | −0.35243660562027307, 0.22578600982671787, −0.5090355586850801, 1.7869327255165413 |

Starting from `z1 = (0.3, −0.7, 1.9)`, `z2 = (−1.1, 0.4, 0.8)`, a path of 95 m
with L = (832, 832, 624) m and the first six of these numbers gives

```text
z1 = ( 0.32429780482653, -0.54384186561124, 1.45111070731095)
z2 = (-0.94610015143301,  0.30771241076337, 0.92745958371495)
```

and with sigma = (3.9, 3.9, 3.21) m/s and the relative velocity (30, −20, 150)
the turbulence is (3.46186192696630, −3.22078680598482, 4.17569244116791) m/s.
