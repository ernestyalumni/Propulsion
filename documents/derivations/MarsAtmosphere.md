# The Martian atmosphere: reference, season, dust, winds and dispersions

**Serves:** a vehicle that flies through the air of Mars, from Hellas at −8 km
to 400 km. It gives a reference column, its change with the season and with
dust, a design wind, and the scatter of density for Monte Carlo runs.
**Builds on:** `PlanetaryAtmospheres.md` (the hydrostatic layers of section 4,
the table above them of section 5, the constants of Mars of section 2.6) and
`WindAndFlightCondition.md` (the wind table of section 3, the random numbers of
section 2). Mars adds data to those types and no second kind of atmosphere.
**Modules:** Rust `Cosmos/Rust/cosmos_atmosphere/src/mars.rs`, C++
`Cosmos/Source/Atmosphere/Mars.h`, golden vectors
`Cosmos/Rust/golden/mars_*.tsv`.

**The property everything rests on.** Hydrostatic balance `dp/dH = -kappa p/T`
is linear and homogeneous in p. Therefore a column is fixed by its temperature
and by one pressure at one altitude. The season sets that pressure, dust sets
the temperature, and every combination is again a column in balance.

*Measured* means computed with the Rust module, by its tests. A *separate
script* is an independent implementation in Python with NumPy and SciPy that
shares no code with it. ln is the natural logarithm. A density ratio is written
as a factor.

## 0. What the sources say

| Short name | Source | Used for |
|---|---|---|
| **COSPAR** | the COSPAR northern-hemisphere mean, in Justus and Braun, *Atmospheric Environments for EDL*, 2007, Table 5.1.1, p. 21 (NTRS 20070032693) | temperature and density to 100 km |
| **MG10** | NASA/TM-2014-217499, *Mars-GRAM 2010 Users Guide*, app. C (NTRS 20140003184) | COSPAR densities every 5 km, from the printed departures; one standard deviation |
| **TM-108509** | NASA TM 108509, *Mars-GRAM 3.34 Programmer's Guide*, 1996, pp. A-25, A-26, B-12 (NTRS 19960036976) | correlation of density perturbations |
| **SK77** | Seiff and Kirk, J. Geophys. Res. 82(28), 1977 | the two Viking entries, molar mass 43.49 g/mol |
| **T93** | Tillman and others, *The Martian Annual Atmospheric Pressure Cycle*, 1993, Tables 1 and 2 | annual cycle at the Viking landers |
| **MCD** | *Mars Climate Database v6.1 Detailed Design Document*, Fig. 12, p. 30 | annual cycle at InSight |
| **F22** | Fang and others, JGR Space Physics 127, e2021JA030145, Table 1 (NTRS 20220005224) | MAVEN densities by species, 180 to 275 km |
| **S18** | Stone and others, JGR Planets, 2018 | exospheric temperature by day |
| **T19** | Trainer and others, JGR Planets 124, 2019, abstract | composition |
| **MTED** | NASA/TM-2001-210935, *Mars Transportation Environment Definition Document*, pp. 3-13, 3-20 to 3-22 (NTRS 20010046858) | what a dust storm does |
| **EM88** | NASA TM 100470, *Environment of Mars, 1988*, Fig. 2-12 (NTRS 19890004816) | a model of a global storm |
| **K20** | Karlgaard and others, InSight reconstruction, Fig. 7 (NTRS 20200003204) | design winds |
| **G08** | NASA/TM-2008-215633, Tables 3-14, 3-15 and 3-18, pp. 3-16 to 3-22 (NTRS 20090022159) | scatter of density over Kennedy Space Center |

The entry profiles of eight landers come from NASA's Planetary Data System. The
four books on this machine have no atmosphere of Mars. Zipfel (pp. 265–266) and
Humble (3.134) treat the Earth's, and `PlanetaryAtmospheres.md` section 7.2
compares them.

Where the sources differ:

| Subject | One says | Another says | Here |
|---|---|---|---|
| Gravity behind the density of COSPAR | COSPAR balances with 3.728 m/s², attraction alone | the library: 3.7187 m/s² at 45°, with the centrifugal part | the library's (section 3.3) |
| Temperature at 140 km | COSPAR 245 K | Viking 1 and 2 measured 166 and 135 K (SK77) | not COSPAR above 100 km |
| Pressure at the areoid | Smith and Zuber 1998: 520 Pa at Ls 0 | three landers: 579 Pa | the landers; they agree with one another to 1.5 % |
| Pressure in a dust storm | MTED Fig. 3-16: density up 25 % at 2.5 km in four days | barometers of the Viking landers in a great storm: 8.716 mbar, near the 8.884 mbar before it (EM88 p. 2-7) | the barometers (section 5.2) |
| Correlation of density perturbations | TM-108509 p. B-12: `exp(-sqrt(sum of squares))` | the program on its p. A-26: `exp(-sum of absolute values)` | the two agree for a change of altitude alone, which is what is used |

## 1. Symbols

Those of `PlanetaryAtmospheres.md` section 1, and

| Symbol | Meaning | Unit | Code name |
|---|---|---|---|
| Ls | solar longitude: 0 at the northern spring equinox, pi/2 at the northern summer solstice | rad | `solar_longitude` |
| D | dust: 0 clear, 1 the regional storm of November 1997, 2 the expected state of a global storm | – | `dust` |
| z_a | altitude above the areoid of the MOLA altimeter | m | `altitude_above_areoid` |
| z | altitude above the level ellipsoid of `Planet::mars().with_level_flattening()` | m | `altitude` |
| P_s(Ls) | mean pressure of a sol at station s | Pa | `PressureStation::pressure` |
| f | seasonal pressure over that of the reference | – | – |
| x | ln of the dispersed density over the undispersed | – | `logarithm` |
| l(z), s(z) | standard deviation of the long and the short part of x; l has a sign | – | `long_deviation`, `short_deviation` |
| Lz | correlation length of the short part, 8 km | m | `SHORT_CORRELATION_LENGTH` |

## 2. The altitude

Sources give altitude above the *areoid*, the level surface of gravity plus
rotation whose mean radius on the equator is 3 396 000 m. The atmosphere of the
library is read at the altitude above the *level ellipsoid*, whose equatorial
radius is the 3 396 190 m of the IAU. Both are level surfaces of one potential,
so their distance is the same everywhere up to the change of gravity: 190 m at
the equator, 189 m at the poles. The level ellipsoid is the higher one, hence

```text
z = z_a - 190 m
```

The real areoid is not an ellipsoid. Summed from the GMM-3 field to degree 60 it
departs from this spheroid by −1185 to +924 m (separate script). That is the
error of an altitude computed from a position without a map of the areoid: up to
11 % of density.

`Planet::mars()` without `with_level_flattening()` has the ellipsoid of the
mapped figure instead, whose poles are 2.2 km lower. An altitude from it is right
at the equator and 2.2 km too great at a pole, a fifth of the density there.

Every altitude below that is called z_a is from a source. The code subtracts
190 m from it once, where the data enter. COSPAR counts from an ellipsoid on
which the pressure was 6.1 mbar, `z_a = z_COSPAR - 2.08 km` (an estimate from
the landed radii of the two Vikings: 2.134 and 2.031 km).

The areoid is not the ground. Landing sites lie from −4.5 to −1.4 km, the floor
of Hellas at −8 km and Olympus Mons above +21 km.

## 3. The reference column to 100 km

### 3.1 The gas

Composition by volume, annual means of Curiosity (T19): CO2 0.951, N2 0.0259, Ar
0.0194, O2 0.00161, CO 0.00058. The sum is 0.99849, and `from_composition`
divides by it. With molar masses 44.0095, 28.0134, 39.948, 31.9988 and 28.0101
g/mol and rigid heat-capacity ratios 7/5, 7/5, 5/3, 7/5, 7/5:

```text
M0 = 43.4870 g/mol,  R/M0 = 191.1942 J/(kg K)
```

SK77 used 43.49 for the Vikings. The three vibrations of CO2 are at 667 (twice),
1333 and 2349 per cm (NIST CCCBDB). `theta = 1.438776877 cm K` times each gives
959.664 K with weight 2 x, 1917.890 K and 3379.687 K with weight x, where
`x = 0.951/0.99849`. The vibrations of N2, O2 and CO are left out: below 300 K
they hold less than 1e-4 of the heat capacity.

| T, K | gamma, measured | gamma from CoolProp 8.1.0 |
|---|---|---|
| 139 | 1.38879 | 1.38874 |
| 200 | 1.35037 | 1.35032 |
| 300 | 1.29308 | 1.29313 |

(CoolProp: ideal-gas heat capacities of the five gases, weighted by mole
fraction.)

*Viscosity.* Sutherland's law with beta = 1.3153e-6 kg/(m s K^½) and S = 158.1 K
is a least-squares fit from 120 to 300 K to the viscosity of the mixture: Wilke's
rule over the dilute-gas correlation of Laesecke and Muzny (2017) for CO2 and
CoolProp 8.1.0 for the rest. The fit is within 1.1 % from 137 to 280 K, −2.8 %
at 120 K and −1.6 % at 300 K. It is for the free stream. A boundary layer is
hotter: beta = 1.6654e-6 and S = 269.0 K fit 190 to 1700 K within 2.9 %. The
often quoted S = 222 K with 1.370e-5 Pa s at 273 K is 8.5 % low at 120 K.

*Collision diameter.* A hard sphere that returns the viscosity has
`sigma² = (5/16) sqrt(m k T/pi)/mu`. It shrinks from 5.49e-10 m at 120 K to
4.48e-10 m at 300 K, and the type holds one value. A mean free path matters where
the air is rare, so the value is that of 139 K, **5.33e-10 m**. Near the ground
(214 K) the mean free path is then 17 % too short, which nothing there feels, and
at 230 K above 200 km 20 % too short.

### 3.2 Temperature

Assumptions: P5 and P6 of `PlanetaryAtmospheres.md`, air at rest and one gravity
g0 = 3.7187 m/s², r0 = 3 380 500 m (its section 2.6). The temperature is linear
in geopotential altitude between these points:

| z_a, m | T, K | warming at D = 1, K |
|---|---|---|
| −8 000 | 214.0 | 10 |
| −2 080 | 214.0 | 10 |
| 2 920 | 213.0 | 10 |
| 7 920 | 205.0 | 13 |
| 17 920 | 188.3 | 14 |
| 27 920 | 175.0 | 13 |
| 37 920 | 162.4 | 15 |
| 47 920 | 152.2 | 19 |
| 57 920 | 144.2 | 18 |
| 67 920 | 139.5 | 14 |
| 77 920 | 139.0 | 10 |
| 100 000 | 139.0 | 0 |

The temperatures are those COSPAR prints at 0, 10, 20 ... 80 and 100 km of its
own altitude, with two estimates. The 213.0 K at 5 km is what its densities at 0,
5 and 10 km need in hydrostatic balance; without that point the temperature there
would be 3.5 K lower. The first point extends the lowest value to the floor of
Hellas; the source ends at −7.08 km.

### 3.3 Pressure, and what the comparison shows

With `rho(z; p_b) = p_b rho(z; 1)`, the base pressure that minimizes the sum of
`(ln rho(z_i; p_b) - ln rho_i)²` over the 22 published densities from −7.08 to
97.92 km is the geometric mean of `rho_i / rho(z_i; 1)`:

```text
p_b = 1076.5 Pa at z_a = -8000 m           (estimate: a fit to published data)
```

| z_a, km | density, COSPAR | density, here | difference |
|---|---|---|---|
| −7.08 | 2.450e-2 | 2.419e-2 | −1.3 % |
| −2.08 | 1.550e-2 | 1.534e-2 | −1.1 % |
| 7.92 | 6.470e-3 | 6.384e-3 | −1.3 % |
| 17.92 | 2.630e-3 | 2.603e-3 | −1.0 % |
| 27.92 | 9.800e-4 | 9.732e-4 | −0.7 % |
| 37.92 | 3.400e-4 | 3.383e-4 | −0.5 % |
| 47.92 | 1.080e-4 | 1.080e-4 | +0.0 % |
| 57.92 | 3.180e-5 | 3.194e-5 | +0.4 % |
| 67.92 | 8.730e-6 | 8.804e-6 | +0.8 % |
| 77.92 | 2.290e-6 | 2.317e-6 | +1.2 % |
| 87.92 | 6.010e-7 | 6.108e-7 | +1.6 % |
| 97.92 | 1.590e-7 | 1.623e-7 | +2.1 % |

Over the 22 levels the root mean square is 1.11 % and the worst 2.05 %.

**The residual is a slope, and gravity explains it.** With
`g0 = GM/R_m² = 3.72787 m/s²`, `r0 = R_m = 3 389 500 m`, the attraction without
rotation, the same temperatures reproduce the 22 densities to 0.24 % (worst
0.44 %). A scan of g0 in steps of 0.01 m/s² has its least residual at 3.73
(separate script). COSPAR's table is in balance with a gravity that leaves out
the turning of the planet. The library keeps its own gravity, because a column that does not
balance in the simulator's gravity would be wrong there, and accepts 2 % at 100
km, where the density of one day scatters by 60 %.

At 100 km the column has T = 139.0 K, p = 3.2762e-3 Pa and rho = 1.23278e-7
kg/m³. At the areoid it has 519 Pa, 213.6 K and 1.272e-2 kg/m³.

One g0 stands for all latitudes. Integrating `dp/dz = -g rho` with the gravity of
the level ellipsoid at a given latitude instead gives, at 100 km, 1.043 of this
pressure at the equator, 1.00004 at 45° and 0.960 at the poles (separate script).

## 4. The reference above 100 km

### 4.1 The model behind the table

No table of the mean density between 130 and 180 km was found, so the nodes are
an **estimate**: a physical model tied to measurements at both ends. Above the
homopause each species i has its own hydrostatic balance, below it the mixture
has one:

```text
dp_i/dz = -m_i g p_i / (k T)      z >= z_h
dp/dz   = -M g p / (R T)          z <  z_h
T = T_J                                                 z_a <= 110 km
T = T_inf - (T_inf - T_J) exp(-sigma_B (H - H_110))     z_a >  110 km   (Bates)
rho = p M/(R T),   p = sum p_i,   M = sum p_i M_i / p
```

It starts from the state of section 3 at the joint, 100 km. Between the joint and
the homopause M goes linearly in z from M0 to that of the mixture there.

| Parameter | Value | From |
|---|---|---|
| T_inf | 250 K | S18: 249 ± 11 K near 15 h |
| N2, Ar, O2 at z_h | 0.0259, 0.0194, 0.0016 | T19 |
| CO, He at z_h | 0.0120, 5.4e-5 | MG10, app. C, 120 to 125 km |
| O at z_h | 0.0061 | fit |
| z_h | 134 km above the areoid | fit |
| sigma_B | 0.0210 per km of geopotential altitude | fit |

The fit is least squares on ln n of the 51 densities of CO2, N2, O and Ar that
F22 gives from 180 to 275 km as `n0 + n1/r² + n2 F10.7/r²`, at the mean of 1/r²
over the orbit and F10.7 = 100: the day side, the Sun 60° from the zenith. The
residual is 13 % rms per species. The mass density of the gases that F22 lists,
argon only below 200 km, is reproduced to 9 % from 182 to 243 km. Oxygen alone
is worse: 32 % low at 182 km and 25 % high at 242 km. What F22 does not list, CO,
O2, helium and argon above 200 km, is 4 % of the model's density at 182 km and
12 % at 242 km.

Checks that did not enter: 211.8 K at 165 km, where S18 finds 216 K over 150 to
180 km; a mean gradient from 110 to 150 km of 1.5 K/km, where S18 finds 1.3 to
2.7.

### 4.2 The nodes

Altitude z_a in km, T in K, M in g/mol, rho in kg/m³. The joint at 100 km is not
a node: the layers give its state.

| z_a | T | M | rho | | z_a | T | M | rho |
|---|---|---|---|---|---|---|---|---|
| 105 | 139.0 | 43.43 | 6.3720e-8 | | 210 | 233.6 | 34.18 | 3.0625e-12 |
| 110 | 139.0 | 43.38 | 3.3024e-8 | | 220 | 236.4 | 31.73 | 1.6135e-12 |
| 115 | 149.4 | 43.33 | 1.6349e-8 | | 230 | 238.7 | 29.16 | 8.8723e-13 |
| 120 | 158.8 | 43.28 | 8.5424e-9 | | 240 | 240.6 | 26.62 | 5.0990e-13 |
| 125 | 167.3 | 43.23 | 4.6612e-9 | | 250 | 242.2 | 24.24 | 3.0641e-13 |
| 130 | 175.0 | 43.17 | 2.6353e-9 | | 260 | 243.5 | 22.12 | 1.9232e-13 |
| 135 | 181.9 | 43.10 | 1.5337e-9 | | 270 | 244.5 | 20.28 | 1.2573e-13 |
| 140 | 188.2 | 42.91 | 9.1351e-10 | | 280 | 245.4 | 18.71 | 8.5269e-14 |
| 145 | 193.9 | 42.70 | 5.5619e-10 | | 290 | 246.2 | 17.38 | 5.9715e-14 |
| 150 | 199.1 | 42.44 | 3.4517e-10 | | 300 | 246.8 | 16.22 | 4.2978e-14 |
| 155 | 203.7 | 42.14 | 2.1785e-10 | | 310 | 247.3 | 15.21 | 3.1652e-14 |
| 160 | 208.0 | 41.79 | 1.3958e-10 | | 320 | 247.8 | 14.30 | 2.3766e-14 |
| 165 | 211.8 | 41.38 | 9.0664e-11 | | 330 | 248.1 | 13.46 | 1.8140e-14 |
| 170 | 215.3 | 40.91 | 5.9630e-11 | | 340 | 248.4 | 12.67 | 1.4043e-14 |
| 175 | 218.4 | 40.36 | 3.9678e-11 | | 350 | 248.7 | 11.93 | 1.1007e-14 |
| 180 | 221.3 | 39.74 | 2.6693e-11 | | 360 | 248.9 | 11.23 | 8.7257e-15 |
| 185 | 223.9 | 39.03 | 1.8147e-11 | | 370 | 249.1 | 10.55 | 6.9896e-15 |
| 190 | 226.2 | 38.24 | 1.2462e-11 | | 380 | 249.2 | 9.91 | 5.6545e-15 |
| 195 | 228.4 | 37.35 | 8.6446e-12 | | 390 | 249.3 | 9.31 | 4.6182e-15 |
| 200 | 230.3 | 36.37 | 6.0560e-12 | | 400 | 249.4 | 8.74 | 3.8073e-15 |

Interpolating them reproduces the model to 0.8 % in density and 0.13 K. The table
weighs what its pressures say to 0.8 % over any 10 km (separate script). Pressure
is `rho R T/M` everywhere, by construction of the type.

Above 275 km nothing was measured by species, and above 400 km the last scale
height of 52 km goes on. This is one state of a layer that varies by large
factors: on the night side with 139 K the density is 0.5 of this at 150 km and
0.2 at 180 km; at perihelion 1.9 and at aphelion 0.28 of it at 182 km (F22). The
dispersions of section 8 allow for that.

## 5. Season and dust

### 5.1 The annual cycle

A third of the air freezes onto the winter pole and returns, twice a year. The
mean pressure of a sol has been fitted with harmonics of Ls,

```text
P_s(Ls) = P_0 + sum_k [ a_k cos(k Ls) + b_k sin(k Ls) ],   k = 1..6
```

| | Viking 1 | Viking 2 | InSight |
|---|---|---|---|
| z_a, m | −3624 | −4481 | −2613 |
| P_0, Pa | 796.91 | 870.04 | 721.50 |
| a1, b1 | 44.835, −53.77 | 53.10, −65.82 | 36.99, −33.99 |
| a2, b2 | −39.28, 39.595 | −42.13, 42.61 | −34.57, 36.77 |
| a3, b3 | −0.01205, 3.0175 | 1.044, 1.941 | −0.6312, −0.6382 |
| a4, b4 | 2.107, −3.6795 | −0.6747, −4.710 | −0.3281, −3.655 |
| a5, b5 | 0.8837, −0.7837 | 0.4269, 0.006949 | 0.1213, 0.6656 |
| a6, b6 | 0, 0 | 0, 0 | 0.6940, 0.8195 |

InSight's coefficients are printed in this form (MCD). T93 prints sine series in
sols for two years at Viking 1 and one at Viking 2, chosen without great dust
storms. They were rewritten in Ls (estimate). Evaluated sol by sol, the rewritten
curves lie within 0.20, 0.15 and 0.14 % of the published ones (separate script,
Ls from the series of Allison and McEwen). The column for Viking 1 is the mean of
its two years, whose P_0 are 796.70 and 797.12 Pa. Each fit covers the whole
year, 0 to 360 degrees of Ls. The published curves fit the sols they were made
on to 0.6 to 0.75 % at Viking 1 and 1.25 % at Viking 2.

**The seasonal column.** Give the column its temperature and a base pressure of
1 Pa; its pressures at the stations are then `q_s`. The base pressure for the
season is the mean over the stations of what each barometer asks for:

```text
p_b(Ls) = (1/3) sum_s P_s(Ls) / q_s
```

No reference pressure enters, so this holds for any temperature, dusty or not.
Without dust the column is the reference times

```text
f(Ls) = p_b(Ls) / 1076.5 Pa
```

which has the mean 1.104, the least value 0.948 at Ls 150°, the greatest 1.237 at
Ls 259°, and is 1 at Ls 115° and 184°. The reference is an atmosphere of northern
summer, when the Vikings came. The stations differ from their common mean by 0.4,
1.3 and 1.4 % rms over the year.

**Assumption M1.** The whole column breathes with the surface pressure, at a
temperature that does not change with Ls. For the lower 45 km the landings bear
this out (section 9.1). In the thermosphere the season acts through the distance
of the Sun, up to a factor of 1.9, which f leaves out.

### 5.2 Dust

Dust absorbs sunlight and warms the air that carries it. A warmer column is
taller, so the density aloft rises though the mass of the column has not changed.

```text
T(H; D) = T(H; 0) + D dT(H)
```

with dT linear in H between the points of section 3.2, and the pressure held by
the barometers as above. `T(H; D)` is again piecewise linear, so nothing changes
in the method.

The warming is the difference of two profiles measured by microwave on 25 and 29
November 1997, before and in a regional storm over Noachis (MTED Fig. 3-15, read
by pixel to about 1 K):

| height, km | 2 | 5 | 10 | 20 | 30 | 40 | 50 | 60 | 70 |
|---|---|---|---|---|---|---|---|---|---|
| before, K | 235.3 | 220.0 | 205.2 | 189.1 | 179.6 | 169.1 | 159.1 | 149.2 | 139.3 |
| during, K | 244.8 | 230.1 | 219.8 | 203.3 | 192.0 | 184.7 | 179.5 | 166.9 | 152.0 |
| difference, K | 9.5 | 10.1 | 14.6 | 14.2 | 12.4 | 15.6 | 20.4 | 17.7 | 12.7 |

The text beside it says about 10 K at 30 km and 20 K at 50 km. Above the node at
67.92 km the warming is taken to fall along a straight line to zero at the joint,
rounded to 1 K at the node between (estimate). It is zero there so that the table
above the joint keeps its temperatures.

**The column aloft.** Two columns with the same pressure at H_s and temperatures
T and T' have, from `d ln p/dH = -kappa/T`,

```text
ln(p'/p) = kappa * integral from H_s to H of (1/T - 1/T') dH,
rho'/rho = (p'/p)(T/T').
```

*Test on the storm itself.* MTED Fig. 3-16 plots rho'/rho for the same two days.
Divided by the ratio that the model gives with D = 1:

| height, km | 2.5 | 10 | 20 | 30 | 40 | 50 | 60 | 68.75 |
|---|---|---|---|---|---|---|---|---|
| figure | 1.25 | 1.26 | 1.35 | 1.45 | 1.55 | 1.70 | 1.98 | 2.26 |
| model, D = 1 | 0.98 | 1.00 | 1.06 | 1.14 | 1.22 | 1.35 | 1.57 | 1.79 |
| quotient | 1.28 | 1.26 | 1.27 | 1.28 | 1.27 | 1.25 | 1.26 | 1.26 |

The quotient is constant to 1.5 % over seven scale heights. So the density follows
from the warming, and the 1.27 is one factor on all altitudes: a rise of the
surface pressure by a quarter in four days, or a reference level that moved by
2.7 km in the reduction. The barometers of the Viking landers rose far less in
the great storms they lived through (section 0). The model leaves the 1.27 out.

**What D may be.** D = 1 is measured, in one storm, at one place. D = 2 gives 190
to 216 K from 18 to 48 km and 180 K at 58 km, which is what MTED p. 3-13 expects
of a global storm: about 200 K to altitudes of 50 to 60 km. Values above 2 have
no support and are refused. A model of Pollack's for an optical depth of 5 in
northern winter, in the afternoon, goes further: 1.8, 3.4, 8.2 and 18 times
COSPAR's density at 38, 58, 78 and 98 km (EM88 Fig. 2-12), where D = 2 gives 1.4,
2.1, 3.6 and 5.0. It contains season, tide and dust together. A mission that must
survive it should fly that case through the density factor of section 8.

### 5.3 Above the joint

At the joint a seasonal, dusty column has the temperature of the reference, so
its pressure and density there differ from the reference by one factor

```text
F = p(z_J; Ls, D) / p_reference(z_J).
```

The table keeps T and M, and every density is multiplied by F. Homogeneity makes
the result balanced again. F is f for D = 0, and 2.40 f and 5.03 f for D = 1 and
2. For comparison, MTED Fig. 3-17 shows the pressure at 126 km going from about
1.5 to between 3 and 5 units in the storm of 1997.

## 6. The design wind

The set that InSight was designed for: 8000 dispersed profiles for 4.5° N, Ls
296°, early afternoon (K20 Fig. 7, read by pixel: east ±1 m/s, north ±0.5 m/s).
It is the only published set found that bounds the wind of Mars at every
altitude. The velocity of the air toward the east and toward the north, m/s:

| z_a, km | E −3 sigma | mean | +3 sigma | N −3 sigma | mean | +3 sigma |
|---|---|---|---|---|---|---|
| −2 | −21.1 | 0.0 | 21.6 | −28.7 | −2.2 | 20.9 |
| 0 | −24.5 | −1.6 | 21.4 | −27.5 | −3.2 | 21.0 |
| 2 | −37.7 | −6.4 | 22.0 | −20.9 | −2.6 | 14.9 |
| 4 | −45.0 | −10.9 | 23.6 | −22.0 | −2.9 | 16.7 |
| 6 | −49.3 | −11.4 | 26.1 | −26.4 | 0.4 | 25.3 |
| 8 | −51.8 | −12.7 | 25.0 | −23.8 | 6.7 | 38.0 |
| 10 | −53.0 | −14.3 | 23.2 | −15.0 | 10.9 | 35.5 |
| 12 | −54.8 | −17.3 | 20.0 | −5.7 | 11.0 | 29.3 |
| 14 | −58.0 | −17.5 | 27.3 | −12.0 | 7.1 | 25.5 |
| 16 | −60.0 | −16.1 | 29.8 | −20.7 | 2.3 | 27.9 |
| 18 | −60.2 | −13.6 | 30.0 | −24.5 | −3.4 | 19.4 |
| 20 | −57.5 | −10.7 | 31.1 | −26.0 | −6.4 | 13.8 |
| 22 | −48.9 | −10.7 | 27.7 | −28.0 | −5.8 | 15.2 |
| 24 | −51.4 | −13.6 | 30.0 | −23.3 | −3.2 | 15.5 |
| 26 | −63.6 | −16.4 | 31.1 | −17.9 | −1.3 | 15.5 |
| 28 | −78.0 | −20.5 | 34.5 | −17.0 | −0.6 | 16.2 |
| 30 | −92.0 | −26.8 | 33.0 | −17.5 | 0.6 | 18.9 |
| 32 | −106.4 | −37.7 | 30.5 | −18.4 | 3.1 | 24.4 |
| 34 | −120.7 | −48.9 | 23.0 | −18.4 | 5.5 | 29.7 |
| 36 | −141.0 | −61.4 | 15.7 | −17.7 | 8.7 | 33.1 |
| 38 | −157.0 | −70.5 | 21.1 | −13.7 | 12.0 | 38.3 |
| 40 | −172.0 | −75.5 | 24.3 | −16.1 | 14.2 | 44.1 |
| 42 | −192.5 | −79.5 | 37.5 | −19.1 | 14.8 | 49.7 |
| 44 | −203.6 | −81.6 | 40.5 | −24.6 | 14.5 | 54.7 |
| 46 | −195.0 | −80.2 | 32.0 | −28.1 | 13.9 | 55.5 |
| 48 | −186.6 | −78.4 | 30.2 | −28.1 | 13.4 | 54.8 |

For a deviation k in units of sigma, separately for each component,

```text
w(k) = mean + k (upper - mean)/3    k >= 0
w(k) = mean + k (mean - lower)/3    k <  0
```

k = ±3 returns the bounds, k = 0 the mean, and a standard normal k a flight of a
Monte Carlo run. The two components are turned into speed and direction at the
rows, and the wind table is linear in those two between rows, not in the
components. **Assumption M2:** one k holds at all altitudes. The figure
gives the bounds at each altitude and not how altitudes go together, and a whole
profile at its bound loads a vehicle more than one that comes back.

The source holds its wind constant above 48 km; that is a bound there, not data.
It says that winds and densities are uncorrelated in this set. The vertical wind
of the set, 3 sigma: 12 m/s at 0, 10 at 2, 6 at 6, 3.6 at 10, and 1.2 to 2.4 m/s
from 14 km up. The wind table is horizontal, so whoever wants it adds it.

This is one site in one season. In northern winter EM88 Fig. 2-13 has a jet from
the west of 120 m/s at 25 km near 45° N and 140 m/s above 30 km near 60° N.

## 7. No gust spectrum for Mars

**No published gust spectrum, turbulence intensity or design gust for Mars was
found.** NASA's design specification for natural environments, SLS-SPEC-159
revision I, section 3.10, marks the atmosphere of Mars as reserved. This module
therefore gives none. Whoever flies in Dryden turbulence on Mars chooses sigma
and L, passes them to `DrydenParameters::new`, and owns the assumption. The short
part of the next section is not turbulence: it is a wave-like change of density
over 8 km.

## 8. Dispersions of density

### 8.1 The model

A density is positive and varies by factors, so its logarithm is dispersed:

```text
rho = rho_0(z) exp(x),   p = p_0(z) exp(x),   x = l(z) n + s(z) u(z)
```

n is one standard normal number for a flight: the error of the whole profile. u
is a stationary Gaussian process of unit variance over altitude with correlation
`exp(-|dz|/Lz)`, independent of n: what comes and goes within the profile. So

```text
var x(z) = l² + s²
cov(x(z1), x(z2)) = l(z1) l(z2) + s(z1) s(z2) exp(-|z1 - z2|/Lz)
```

This is the process that is meant. The code holds it on knots. There the
covariance is exact, and between knots it is a little higher, as computed below.

Temperature, speed of sound and viscosity stay, and the mean free path is divided
by exp(x).

**Assumption M3.** Pressure takes the factor of density. For a constant factor
that is exact. For one that grows with altitude the balance would ask for a
temperature change of `dT/T ≈ (R T/(M g)) dx/dz`. For the long part between 30
and 100 km that is 5 % for one standard deviation, 7 K, of the size of the 7 to
20 K by which the measured temperatures scatter. The Mach number is then off by
2 %. The short part is made of waves, which are not in balance.

The median of rho is rho_0. Its mean is rho_0 exp((l² + s²)/2), 20 % more at 100
km.

**The Markov form.** The process with exponential correlation is the Gaussian
Markov process. On knots at spacing h, with `a = exp(-h/Lz)`,

```text
u_0 = n_0,   u_{k+1} = a u_k + sqrt(1 - a²) n_{k+1}
```

has unit variance, by induction `a² + (1 - a²) = 1`, and correlation `a^m` over m
knots, which is `exp(-m h/Lz)` exactly. This is Eq. (16) of TM-108509 with its
Lz = 8 km, taken there from the structure functions of the two Viking entries and
said to hold up to 100 km.

Between two knots, with theta in [0, 1] from the lower to the upper,

```text
u(z) = [ (1 - theta) u_k + theta u_{k+1} ] / sqrt( 1 - 2 theta (1 - theta)(1 - a) )
```

The variance of the bracket is `(1-theta)² + theta² + 2 theta (1-theta) a`, which
is the number under the root. So u has unit variance at every altitude and is
continuous; plain interpolation would lose 13 % of the variance halfway. An
integrator meets a function that is smooth between knots.

The price is the correlation of two altitudes that are not both knots. With the
weights w of the formula above it is `sum_ij w_i(z1) w_j(z2) a^|i-j|`, which is
never below `exp(-|dz|/Lz)`. The excess is at most 0.137, for altitudes 2.2 km
apart, at most 0.10 beyond 5 km, 0.065 beyond 8 km and 0.021 beyond
16 km. So u is smoother than the Markov process within a step: a vehicle that
crosses 2.5 km sees a straight ramp and no finer structure.

The knots lie at `z = -10 000 m + 2 500 m k`, k = 0 to 64, that is to 150 km.
Beyond both ends u keeps its end value. a = 0.7316156.

**The random numbers.** A flight has a stream (seed, trajectory, channel). The
numbers `m_j`, j = 0, 1, 2 ... are the four of `standard_normals(0, 0)`, then
those of `standard_normals(1, 0)`, and so on: `m_j` is number `j mod 4` of step
`j / 4`, block 0. Then `n = m_0` and `n_k = m_{k+1}`, k = 0 to 64: 66 numbers, 17
draws. A dispersion is thus a function of its stream. A kernel builds it at the
start of a flight, or again after a pause, with the same bits.

### 8.2 The deviations on Mars

z_a in km, standard deviations of ln rho. **A** is the short part. **E** is the
total for a column with the right season, **D** the total for the reference
without season. The long part is `l = sqrt(E² - A²)` or `sqrt(D² - A²)` at the
rows. l and s are linear in z between the rows and constant beyond them.

| z_a | A | D | E | | z_a | A | D | E |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.020 | 0.12 | 0.07 | | 80 | 0.170 | 0.49 | 0.43 |
| 5 | 0.020 | 0.12 | 0.07 | | 85 | 0.195 | 0.64 | 0.58 |
| 10 | 0.023 | 0.12 | 0.07 | | 90 | 0.226 | 0.65 | 0.58 |
| 15 | 0.026 | 0.12 | 0.07 | | 95 | 0.260 | 0.66 | 0.58 |
| 20 | 0.031 | 0.12 | 0.06 | | 100 | 0.300 | 0.68 | 0.61 |
| 25 | 0.035 | 0.12 | 0.07 | | 105 | 0.325 | 0.77 | 0.70 |
| 30 | 0.041 | 0.14 | 0.09 | | 110 | 0.350 | 0.84 | 0.76 |
| 35 | 0.047 | 0.18 | 0.14 | | 115 | 0.375 | 0.86 | 0.79 |
| 40 | 0.054 | 0.22 | 0.17 | | 120 | 0.400 | 0.88 | 0.82 |
| 45 | 0.062 | 0.25 | 0.21 | | 125 | 0.425 | 0.90 | 0.85 |
| 50 | 0.072 | 0.26 | 0.22 | | 130 | 0.451 | 0.91 | 0.86 |
| 55 | 0.083 | 0.27 | 0.24 | | 150 | 0.450 | 0.95 | 0.92 |
| 60 | 0.096 | 0.31 | 0.28 | | 180 | 0.450 | 1.00 | 1.00 |
| 65 | 0.111 | 0.39 | 0.36 | | 200 | 0.450 | 1.06 | 1.06 |
| 70 | 0.127 | 0.40 | 0.36 | | 250 | 0.450 | 1.20 | 1.20 |
| 75 | 0.147 | 0.41 | 0.36 | | | | | |

- A is published to 195 km: (high − average)/average in the sample of MG10. It
  is held above.
- D and E are **estimates**: smooth curves through the standard deviation of
  `ln(rho_entry/rho_model)` over the entries of seven or eight landers, before
  and after the season. Recomputed for the columns of this note, the scatter
  after the season is 0.077, 0.049, 0.082, 0.172, 0.220, 0.280, 0.355, 0.424,
  0.551 and 0.604 at 10, 20, 30, 40, 50, 60, 70, 80, 90 and 100 km (separate
  script). Eight profiles give a standard deviation to about 25 %. Above 125 km
  the values are an allowance for season, solar activity and day against night
  together.
- They include the weather of those days, dust too: Spirit came in after a storm.
  With D known the scatter should be smaller. Eight entries cannot say by how
  much, and the same table is used.
- The landings lie between 15° S and 68° N. None was in polar winter or in a
  global storm.

*Correlation.* The residuals of the entries correlate over 5, 10, 20, 30 and 50
km by 0.96, 0.91, 0.78, 0.67 and 0.62 (25 to 100 km). The model gives 0.93, 0.90,
0.87, 0.86 and 0.84. It is right for the depth of the layer that decelerates a
vehicle, two scale heights, and keeps too much memory beyond, which overstates
the scatter of integrals such as the range. One number and one length cannot do
better.

*Horizontal distance.* TM-108509 decorrelates the perturbation also over a
horizontal length `Lh = 30 km + 0.01875 km (z_a/km)²`, 30 km at the ground and 87
km at 55 km. Here u depends on altitude alone. A vehicle that glides at one
altitude for more than Lh meets a constant error where Mars-GRAM would vary it.
For heating and range that is the severer assumption.

### 8.3 The deviations on the Earth

G08 Table 3-14 gives the greatest and least density over Kennedy Space Center as
departures from the Patrick Reference Atmosphere of 1963, and says that they are
close to three standard deviations. Then

```text
|l| = [ ln(1 + greatest) - ln(1 + least) ] / 6
```

| z, km | greatest, % | least, % | l | | z, km | greatest, % | least, % | l |
|---|---|---|---|---|---|---|---|---|
| 0 | 12.0 | −3.6 | +0.0250 | | 30 | 7.8 | −7.3 | −0.0252 |
| 2 | 6.1 | −3.0 | +0.0149 | | 35 | 10.3 | −10.6 | −0.0350 |
| 4 | 3.7 | −2.1 | +0.0096 | | 40 | 12.5 | −14.8 | −0.0463 |
| 6 | 3.2 | −2.2 | +0.0090 | | 50 | 16.3 | −21.3 | −0.0651 |
| 8 | 3.1 | −4.0 | −0.0119 | | 60 | 19.4 | −25.4 | −0.0784 |
| 10 | 3.0 | −6.8 | −0.0167 | | 70 | 23.6 | −25.1 | −0.0835 |
| 15 | 7.0 | −9.7 | −0.0283 | | 80 | 19.0 | −18.9 | −0.0639 |
| 20 | 7.5* | −6.1 | −0.0225 | | 90 | 10.9 | −11.8 | +0.0382 |
| 25 | 5.9 | −6.1 | −0.0200 | | | | | |

\* The source prints 4.5, a misprint. Its own columns show it: the greatest density
beside that number is 0.1002 kg/m³, and the density of the reference atmosphere
is 0.09317 kg/m³, once from the least density with its −6.1 % (0.0932) and once
from the hot and the cold profile of Table 3-18, each with its own departure from
that atmosphere. The quotient is 1.075. The 16 other rows were put to the same
test, and one fails. At 2 km the reference is 0.9789 kg/m³, so the printed
densities 1.047 and 0.9947 are +7.0 % and +1.6 % and not +6.1 % and −3.0 %. The
least one must be wrong: it is above the 0.9476 of the hot day of Table 3-18.
Which of the two greatest ones is right cannot be told. The percentages are kept,
because Table 3-15 supports them; with +7.0 % l would be 0.0164.

**The sign.** Air that is dense at the ground is cold, falls off faster with
altitude, and is thin aloft. G08 p. 3-17 says so: large positive deviations at
the surface go with large negative ones at 15 km and above, and p. 3-20 puts the
levels of least change at 8 and 86 km. So l changes sign there, and one number n
moves a whole profile between a cold and a hot day. The deviation passes through
zero between 6 and 8 km and between 80 and 90 km, where the source has 1 and 4 to
6 %.

**The same source, three more times.** None of this went into the table.

- *The densities themselves.* `ln(greatest/least)/6` from the columns in kg/m³
  equals |l| to 1.5e-4 in every row but the misprinted one at 2 km.
- *Table 3-15*, the coefficient of variation of density over the year, to 44 km:

  | z, km | 0 | 2 | 4 | 6 | 8 | 10 | 15 | 20 | 25 | 30 | 35 | 40 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | Table 3-15, % | 1.80 | 1.50 | 0.97 | 0.74 | 0.90 | 1.63 | 2.78 | 2.27 | 2.00 | 2.52 | 3.48 | 4.55 |
  | 100 abs(l) | 2.50 | 1.49 | 0.96 | 0.90 | 1.19 | 1.67 | 2.83 | 2.25 | 2.00 | 2.52 | 3.50 | 4.63 |

  They agree to 3 % except at 0, 6 and 8 km, where the extremes are not
  symmetric and |l| is 39, 21 and 32 % too great. At 20 km the misprint would
  have been 21 % too small.
- *Table 3-18*, a cold and a hot day from the ground to 90 km, each in
  hydrostatic balance. `ln(cold/hot)/6` is positive at the ground, changes sign
  between 6 and 8 km and again between 86 and 88 km, and is negative between.
  That is the sign of l, and the two differ by 0.015 at most. They need not be
  equal: l is the envelope of all days and not the difference of two.

The table has no short part, since the source gives no correlation over altitude.
Above 30 km the source calls its data somewhat speculative. The departures are
from the Patrick atmosphere and not from the U.S. Standard Atmosphere, whose own
departure from the mean over Florida is not included. As a check, the sample
output of Earth-GRAM 2023 (NTRS 20230014404, app. C) has 4.72 % at 40 km near 22°
N, where this table has 4.6 %.

## 9. Comparisons

### 9.1 Landings

Measured density over the seasonal column without dust. None of these profiles
entered the reference or the season.

| z_a, km | Pathfinder | Spirit | Opportunity | Phoenix | Curiosity | InSight |
|---|---|---|---|---|---|---|
| Ls | 142.7° | 327.7° | 339.1° | 76.7° | 150.7° | 295.7° |
| 10 | 0.95 | 1.00 | 0.85 | 1.03 | 0.88 | 0.99 |
| 15 | 0.91 | 1.00 | 0.88 | 1.02 | 1.05 | 0.99 |
| 20 | 0.91 | 1.00 | 0.96 | 0.98 | 1.06 | 1.02 |
| 30 | 0.93 | 1.12 | 1.08 | 0.90 | 1.02 | 1.09 |
| 40 | 0.93 | 1.32 | 1.15 | 0.77 | 0.98 | 1.15 |
| 50 | 1.02 | 1.57 | 1.23 | 0.73 | 0.98 | 1.18 |
| 60 | 1.14 | 1.81 | 1.26 | 0.69 | 1.13 | 1.30 |
| 80 | 0.71 | 2.16 | 1.55 | 0.83 | 0.83 | 1.87 |
| 100 | 0.38 | 2.61 | 1.30 | 1.10 | 0.54 | 1.63 |

From 10 to 30 km, where a vehicle slows down, the six lie within 15 %. Curiosity stays
within 7 % from 12 to 50 km.

*Dust.* The three entries of the dusty season are denser aloft. With D = 1 the
root mean square of ln(measured/model), every 5 km from 20 to 100 km, falls from
0.61 to 0.09 for Spirit and from 0.39 to 0.17 for InSight. For Opportunity,
three weeks after Spirit, it rises from 0.26 to 0.35: D is near 0.5 there. For
Spirit the model with D = 1 is within 16 % at every altitude from 20 to 100 km,
and its mean temperature from 20 to 70 km is 2.2 K too low, though the warming
was measured in another storm six years before. That is the strongest evidence
for section 5.2.

InSight's mean design density reads 1.0e-6 kg/m³ near 91 km (K20 Fig. 7a). The
column has 4.8e-7 there with D = 0 and 1.10e-6 with D = 1.

### 9.2 Viking on the ground

| | pressure, Pa | temperature, K | density, kg/m³ |
|---|---|---|---|
| Viking 1, measured (SK77 Table 3) | 762 | 237.3 | 0.01680 |
| column at Ls 97.0°, −3624 m | 766 | 214.0 | 0.01873 |
| Viking 2, measured | 782 | 225.6 | 0.01813 |
| column at Ls 117.6°, −4481 m | 775 | 214.0 | 0.01895 |

The pressures agree to 1 %. The air at a lander in the afternoon is 23 K warmer
than the column, which has no boundary layer and no time of day, so the density
at the ground can be 11 % too great by day.

### 9.3 The classroom equations of NASA Glenn

With h in m, taken as z_a: `T = 242.1 - 0.000998 h` below 7000 m and
`T = 249.7 - 0.00222 h` above, in K, `p = 0.699 exp(-0.00009 h)` in kPa,
`rho = p/(0.1921 T)`. They are curve fits, used here for comparison only.

| z_a, km | 0 | 10 | 20 | 30 | 50 | 80 | 100 |
|---|---|---|---|---|---|---|---|
| T, Glenn | 242.1 | 227.5 | 205.3 | 183.1 | 138.7 | 72.1 | 27.7 |
| density over the reference | 1.18 | 1.22 | 1.37 | 1.70 | 3.46 | 21.5 | 132 |

The two laws do not balance: the scale height of 11.1 km asks for 215 K at every
altitude, and the temperature reaches zero at 112 km. They are 20 % off to 10 km
and unusable for an entry.

### 9.4 Mars beside the Earth

At −3.6 km, a landing site, over the year: density 0.0167 to 0.0218 kg/m³, 70
times less than at sea level. Pressure scale height `R T/(M g0)` 11.0 km against
8.4 km. Speed of sound 234 m/s against 340 m/s.

## 10. Errors found in the sources

| Where | Finding | How it was settled |
|---|---|---|
| COSPAR table | its densities balance its temperatures only with 3.728 m/s² | section 3.3 |
| MTED Fig. 3-16 | all densities a factor of 1.27 too great for the temperatures of Fig. 3-15 at constant surface pressure | section 5.2 |
| NASA Glenn's pages | the present page has 0.669 kPa above 7 km, the older one 0.699 | only 0.699 is continuous at 7 km |
| G08 Table 3-14, Kennedy, 20 km | greatest departure 4.5 %, should be 7.5 | section 8.3 |
| G08 Table 3-14, Kennedy, 2 km | the densities do not fit the percentages, 0.9947 kg/m³ least of all | open; the percentages are used, section 8.3 |
| InSight's label in the archive | reference radius 3996.19 km | surely 3396.19; the radial distance does not depend on it |

## 11. Tests that follow from the mathematics

1. Runge–Kutta integration of `dp/dz = -g rho` with the gravity of the planet at
   45° on the level ellipsoid, rotation included, gives the pressure at the joint
   to 1e-4. The integration uses neither H nor the closed form.
2. The weight of the air between two altitudes 10 km apart is the difference of
   their pressures to 1 % above the joint, for the reference and for a dusty
   season.
3. Every field is continuous at every base, node and joint, for several seasons
   and dusts.
4. The 22 densities of COSPAR: 1.11 % rms, 2.05 % at worst. With the attraction
   alone, 0.24 % rms: the explanation of section 3.3.
5. The level surface through 3 396 000 m lies 190 m under that through 3 396 190
   m at the equator and at the poles.
6. A season only scales: at two values of Ls with the same dust, p and rho have
   one ratio at all altitudes and T is the same.
7. At every Ls the column passes within 4 % of each barometer, and the mean of
   the three quotients is one, for every D.
8. The cycle at Viking 1 has the published extremes of both years, 8.999 and
   6.813, 8.975 and 6.839 mbar, near Ls 260° and 148°, and Viking 2 those of its
   year, 9.808 and 7.403.
9. f has mean 1.104, extremes 0.948 and 1.237 at 150° and 259°.
10. The six landings of section 9.1, and Spirit and InSight with dust.
11. The quotient of section 5.2 is constant to 1.5 % from 2.5 to 69 km.
12. The temperature of D = 2 is 180 to 217 K from 18 to 58 km.
13. gamma against CoolProp; viscosity against the reference values; sigma returns
    the viscosity at 139 K by Chapman and Enskog.
14. The wind returns its mean and both bounds at every altitude of the table, and
    is linear in k on each side.
15. Over many flights ln of the density factor has the mean 0 and the variance
    l² + s². Its covariance is that of section 8.1: without a sample, from the
    weights of the knots, 1 at one altitude, `a^m` on knots, and at most 0.137
    above the exponential between them.
16. A dispersed state obeys the gas law with the same T, a and mu.
17. The density over Kennedy: cold air is dense below 7 km and thin at 15 to 80
    km. The deviations agree with the three other tables of section 8.3.
18. The table of section 9.3.
19. Degrees instead of radians, D outside [0, 2], negative and non-finite numbers
    are refused. An altitude that is not a number gives a result that is not one.
20. The pressure at any altitude is the weight of the whole column above it, by
    Simpson's rule on the density alone, to 1e-4.
21. The density scale heights that COSPAR prints beside its densities, at 10 to 90
    km, to 1.5 %. No fit used them.
22. The nodes of section 4.2 from the model of section 4.1, integrated again: 0.05
    K, 0.005 g/mol, 6e-5 of density.
23. The Viking harmonics of section 5.1 against the published series in time,
    carried over by Kepler's equation and not by a fit: 0.15 %.
24. The two Viking entries: every density from the ground to 100 km lies within
    1.5 of the standard deviations of section 8.2 of the column of its season.

## 12. What is not modelled

- **Latitude and time of day.** One column stands for the planet. At 20 km the
  density varies by a factor of 2.5 between 75° S and 72° N over the year (Justus
  and others 2003, NTRS 20030062261).
  Pathfinder came in at 3 h at night and met 0.4 of the column's density at 90 to
  100 km. For a given site and hour a climate database is needed. None was run.
- **The boundary layer**, 23 K at a lander in the afternoon.
- **The polar night**, 165 to 190 K below 20 km.
- **Solar activity** and the season of the thermosphere.
- **The areoid** beyond an ellipsoid: up to 1.2 km of altitude.
- **Gusts** (section 7), vertical wind, dust that erodes or charges.
- The gas constants above the homopause: gamma, viscosity and collision diameter
  are those of the lower air.
- The change of composition with the season, 1 % of M.

## 13. What the code provides

```text
altitude_above_level_ellipsoid(altitude above the areoid)     m
mars_air()                                      PerfectGas of section 3.1
reference_atmosphere()                          sections 3 and 4
PressureStation: Viking1, Viking2, InSight
  .altitude_above_areoid()  .pressure(Ls)       m; Pa, section 5.1
MarsSeason::new(Ls, D)                          Ls in [0, 2 pi], D in [0, 2]
  .atmosphere()                                 section 5
insight_design_wind(k east, k north)            WindProfile, section 6
DensityUncertainty::new(altitudes, l, s)        any planet
  .long_deviation(z)  .short_deviation(z)
mars_density_uncertainty(Reference or Season)  section 8.2
kennedy_density_uncertainty()                   section 8.3
DensityDispersion::none(), ::sample(stream)     section 8.1
  .long_part()  .short_part(z)
  .logarithm(uncertainty, z)  .density_factor(uncertainty, z)
dispersed_state(state, factor)
```

Altitudes of functions are above the level ellipsoid of the planet. A flight
builds its atmosphere and its uncertainty once on the host. Both are plain data.
In a kernel a flight samples a dispersion of 66 numbers, reads the state of the
air, multiplies density, pressure and dynamic pressure by the factor at its
altitude, and divides the mean free path by it.

## 14. Check values

Measured, and equal to 1e-14 to the separate script of sections 3 and 5. All in
double precision. z_a is above the areoid; the functions take z_a − 190 m.

| Column | z_a, m | T, K | p, Pa | rho, kg/m³ |
|---|---|---|---|---|
| reference | −8 000 | 214 | 1076.5 | 0.02631028453 |
| reference | 0 | 213.5836406 | 519.2480765 | 0.01271546349 |
| reference | 37 920 | 162.4 | 10.50377829 | 3.382866077e-4 |
| reference | 100 000 | 139 | 3.276225778e-3 | 1.232776386e-7 |
| reference | 123 456 | 164.6752 | 1.779342594e-4 | 5.620015464e-9 |
| reference | 399 000 | 249.39 | 9.14916144e-10 | 3.881527457e-15 |
| Ls 97°, D = 0 | −3 624 | 214 | 766.304344 | 0.01872892274 |
| Ls 97°, D = 0 | 61 000 | 142.7494891 | 0.6242310015 | 2.287157408e-5 |
| Ls 259°, D = 1 | −3 624 | 224 | 893.4254374 | 0.0208610219 |
| Ls 259°, D = 1 | 30 000 | 185.7900796 | 39.26422996 | 1.105350082e-3 |
| Ls 259°, D = 1 | 100 000 | 139 | 9.71153319e-3 | 3.654250225e-7 |

The two rows above 100 km were added later and are confirmed by a second script,
written from this note.

One dispersion, from the stream of seed 0x0123456789ABCDEF, trajectory 7, channel
3, with the deviations E of section 8.2. Here z is above the level ellipsoid, as
the functions take it. A separate script draws the random numbers itself, from
the description in `WindAndFlightCondition.md`. n = 0.4944544266451398.

| z, m | u(z) | x(z) |
|---|---|---|
| −9 000 | −0.030124073725995702 | 0.032566529818106565 |
| 0 | 1.8637384100741077 | 0.07044377949410863 |
| 30 000 | −1.439958238099917 | −0.018779108556316204 |
| 61 234.5 | 1.359665218257761 | 0.27758355310658545 |
| 100 000 | −0.7224996010934319 | 0.046853161469880444 |
| 160 000 | 1.9404103141044589 | 1.2851669458928578 |

The C++ twin was written from this note and returns these numbers. Beyond them,
`Cosmos/Rust/golden/mars_*.tsv` compares the two languages at 1419 points: a
relative 2e-15 is allowed where one elementary function enters and 3e-14 where an
exponential does; the greatest difference seen is 3.1e-15.
