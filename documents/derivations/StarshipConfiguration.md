# Starship and Super Heavy: data, masses, structure, shape and stability

Rust `cosmos_flight::starship`, C++ `Cosmos/Source/Flight/Starship/`. Frames, units and
signs are those of `Cosmos/VEHICLE_LIBRARY.md`. The module turns public numbers about
Starship version 3 (Flights 12 to 16, 2026) into the parts that `cosmos_flight::simulation`
flies, and into a linear model of the attitude loop. Notes it builds on:

| Name | Note | What is taken from it |
|---|---|---|
| NP | `NozzlePerformance.md` | thrust, flow and separation of an engine |
| CE | `ChemicalEquilibrium.md` | ideal c*, thrust coefficient, equivalent heat capacity ratio |
| PS | `PropellantSlosh.md` | slosh mass, station, frequency, damping of plain tanks |
| FM | `FreeFreeBeamModes.md` | sections, liquid columns, modes, shapes |
| FB | `FlexibleBodySixDegreesOfFreedom.md` | integrals of the shapes, equations of motion |
| TV | `ThrustVectorControl.md` | gimbal, feedback, filters, margins |
| SA | `StripAerodynamics.md` | loads on strips, faces, flaps, fins |
| SF | `SixDegreeOfFreedomFlight.md` | the vehicle, its tables, the step |

Three kinds of numbers appear: **official** (SpaceX or a public government document),
**measured** or **published estimate** (third parties), and **ESTIMATE** (ours). Section 12
lists every estimate with what hangs on it. Two public FAA documents contain pages marked
as controlled; nothing here comes from them, nor from the cutaway drawing in the
environmental assessment of 2024. The domes and header tanks are therefore computed from
volumes (section 4).

## 0. What the books contribute

- **Sutton ch. 2, 3** relates thrust, flow, c* and C_F: (2-6), (2-13), (3-30), (3-33). They
  close the engine (section 3). **Ch. 4** has the ideal velocity (4-6) and its sum over
  stages (4-35), (4-36), section 9.3.
- **Ullage.** Sutton (p. 196) gives 3 to 10 % of the tank. Humble (sec. 5.4.4) gives 1 to
  3 %, and then takes 10 % in his own example. 3 % is the value both ranges contain.
- **Wie sec. 9.1** derives the pitch plane with a gimballed engine and one slosh pendulum,
  (9.1) to (9.4): pole and zero of the wave, frequency √(F/(Mℓ)). He takes moments about
  the centre of mass; section 10 takes them about O, because the centre of mass moves.
- **Zipfel** and Wie give no method for the vehicle's data themselves.

## 1. Frames, heights, sources

Heights are counted as the sources count them: on the ship from the lower edge of its skirt,
on the booster from the exits of its outer nozzles. The station in the body frame is

    x = height − height of the gimbal plane.

Origin O lies on the axis in the gimbal plane, x to the nose, z to the heat shield
(windward), y = z × x. A part at radius r and azimuth α, counted from the windward side
counterclockwise seen from above, lies at

    y = −r sin α,   z = r cos α.                                              (1.1)

| Key | Source |
|---|---|
| SX-VEHICLE | SpaceX vehicle page, as served 2026-12-25 |
| X-R3SPEC, X-350BAR, X-THROTTLE | posts of 2024-08-03, 2023-05-13, 2020-08-18 |
| FAA-PEA2022, FAA-WR2023A, FAA-WR2023B, FAA-EA2024, FAA-DEA2026, FAA-EIS39A-C2 | FAA environmental documents, pages of the PDF named where used |
| NASA-EA2019 | NASA environmental assessment for LC-39A, 2019 |
| DLR-2022, DLR-2025 | Wilken et al., HiSST-2022-0210; Herberhold et al., CEAS Space Journal 2025 |
| EDA-TOUR, EDA-R1R2 | Everyday Astronaut, 2021 and 2022 |
| GH-DIM | "Starship and Super Heavy dimensions", github.com/spacecraft-models/starship, **CC BY-SA 4.0**: measured on photographs |
| RW-TANKS | Ring Watchers, 2024-12-24 |
| SX-MARS2017T | SpaceX transcript, 2017 |
| WP-SHIP | Wikipedia, ship |
| NIST-304 | NIST cryogenic properties of 304 steel |
| WEBCAST-FR, WEBCAST-SB | telemetry read from the webcasts, both on GitHub, MIT |

Addresses are in `citations.json` of the module.

### 1.1 The ship

| Quantity | Value | Kind and source |
|---|---|---|
| radius R; length; nose | 4.5; 52.1; 13.7 m | official (52 m, GH-DIM 52.1); measured GH-DIM |
| gimbal plane over skirt | 2.58 m, +0.6/−0.2 | ESTIMATE: exits level with the skirt (RW-TANKS), plate 2.58 m above (GH-DIM) |
| edge of the forward dome | 31.4 ± 0.4 m | ESTIMATE from rings (RW-TANKS, GH-DIM) |
| payload bay begins | 32.9 m | measured GH-DIM |
| depth of domes | 2.25 m | ESTIMATE: ellipsoids (RW-TANKS) twice as wide as deep |
| propellant, all tanks | 1.6e6 kg | official SX-VEHICLE |
| of it in the headers | 30,650 kg | official for version 1, FAA-EA2024 p. 13; "approximately 31 t" in FAA-DEA2026 p. 88 |
| header volumes O₂, CH₄ | 19, 17 m³ | published estimate DLR-2022 |
| residuals O₂, CH₄ | 10,000; 4,000 kg | official for Flight 1, FAA-WR2023A p. 6; a later assessment has about 70,000 kg in the main tanks at landing, 9.3 |
| ullage of main tanks | 0.03 | ESTIMATE, section 4.1 |
| dry mass | 126 ± 15 t | published estimate DLR-2025 |
| payload | 100 t; 34 to 38 t flown | official SX-VEHICLE |
| heat shield; reach | 10.4 t; ±105° | DLR-2025 (version 1); from photographs GH-DIM |
| 3 sea-level engines | radius 1.1 m, azimuth 0, 120, 240°, gimballed | count official; places ESTIMATE |
| 3 vacuum engines | radius 3.2 m, azimuth 60, 180, 300°, fixed | count official; radius at most this (GH-DIM), azimuth assumed |

Exits of all six at height 0.

| Flap, one of a pair | forward | aft |
|---|---|---|
| area; reach from the hinge | 15.1 m²; 3.7 m | 42 m²; 3.85 m |
| hinge from (height, radius) to | (43.3, 4.0) – (48.6, 2.2) m | (0.75, 4.5) – (15.0, 4.5) m |
| azimuth of hinge; of the extended plane | 98°; 112° | 90°; 90° |
| centroid (height, radius) | (44.9, 5.2) m | (6.5, 6.2) m |
| largest folding | 80° ESTIMATE | 80° ESTIMATE |
| mass at 60 kg/m² | 910 kg ESTIMATE | 2,520 kg ESTIMATE |

Outlines measured (GH-DIM). The other flap of a pair is the mirror image y → −y.

### 1.2 The booster

| Quantity | Value | Kind and source |
|---|---|---|
| radius | 4.5 m | official |
| skirt edge | 2.75 m | measured GH-DIM |
| thrust plate, floor of the oxygen | 2.7 m | ESTIMATE between 2.8 and 2.5 m (GH-DIM) |
| gimbal plane | 2.58 − (10·0.2 + 3·0.5)/13 = 2.3108 m | mean of the thirteen plates that turn |
| top of the tank wall | 69.3 ± 0.3 m | measured GH-DIM: 3.0 m below the top of the truss |
| top of the truss | 72.3 m | official 72 m; GH-DIM |
| depth of the common, forward dome | 2.25; 1.9 m | ESTIMATE; measured GH-DIM |
| radius of the methane tube | 1.5 m | reported, GH-DIM |
| propellant | 3.65e6 kg | official |
| residuals O₂, CH₄ | 22,000; 14,000 kg | official example, FAA-EIS39A-C2 p. 5 |
| kept for the return, beyond residuals | 330 t (310 to 355) | ESTIMATE from webcasts, 9.3 |
| dry mass with truss | 319 ± 45 t | published estimate DLR-2025 |
| truss | 9.0 t | ESTIMATE: the ring it replaces, 9,072 kg, FAA-WR2023B |
| engines: 3 | exit −0.5 m, radius 1.1 m, azimuth 0, 108, 252°, gimballed | measured GH-DIM, 0.1 m and 3° |
| 10 | −0.2 m, 2.5 m, 18° + 36°k, gimballed | same |
| 20 | 0 m, 4.4 m, 9° + 18°k, fixed | same |
| 3 grid fins | 11.7 m², height 65.35 m, radius 6.8 m, azimuth 0, 90, 270° | measured GH-DIM |
| their travel; mass | ±45°; 4.5 t each | ESTIMATE; ESTIMATE, earlier fins had 3 t |

### 1.3 Materials and liquids

| Quantity | Value | Source |
|---|---|---|
| wall | 3.97 mm | reported WP-SHIP |
| steel: density; ν | 7900 kg/m³; 0.3 | assumed; a ring of 1.83 m then has the reported 1622 kg |
| E at 90 K; at 293 K | 214.1; 199.5 GPa | NIST-304 |
| O₂ at 70 K, 6 bar: ρ; ρc²; ν; σ | 1237.8 kg/m³; 1.412 GPa; 3.02e-7 m²/s; 0.0184 N/m | CoolProp 8.1.0 |
| CH₄ at 95 K, 6 bar | 446.1; 1.008 GPa; 4.03e-7; 0.0162 | CoolProp 8.1.0 |

The temperatures are ESTIMATES: SpaceX speaks of liquids 10 to 12 % denser than at the
boiling point (SX-MARS2017T).

### 1.4 What nobody has published

One struct, so that a study can vary it. All ESTIMATES.

| Quantity | Value | Why |
|---|---|---|
| stiffness over that of the bare skin | 1 | leaves out stringers: a lower bound |
| structural damping ratio | 0.005 | NASA for SLS when structure and control interact (NTRS 20190033320; 0.01 for loads); a model of Saturn V had 0.004 to 0.008 (TN D-4872) |
| height of the attitude sensor, ship; booster and stack | 33; 60 m | section 10.4 |
| slosh damping ratio | 0.01 | section 6.3 |
| lag of chamber pressure | 0.2 s | turbopumps need a few tenths |
| gimbal actuator | 30 rad/s, ζ 0.7, 20°/s | the Shuttle engine was built for 30 rad/s² and 20°/s (Sutton table 18-2); a step of 1.9° asks 30 rad/s² of this one |
| gimbal range | 15° | reported EDA-R1R2 |
| lag and rate of flaps and fins | 0.2 s, 20°/s | electric motors on 2.5 t |
| hottest skin | 1200 K | between bare steel and a glassy tile |

## 2. The nose

A circle of radius ρ, tangent to the cylinder at the base, pointed at a distance L ahead of
it. With s counted from the base, r(s) = √(ρ² − s²) − (ρ − R). Setting r(L) = 0:

    ρ² − L² = (ρ − R)²  ⇒  ρ = (R² + L²)/(2R)                                 (2.1)
    r(s) = √(ρ² − s²) − (ρ − R),  R for s ≤ 0,  0 for s ≥ L                    (2.2)

The code writes r = (L² − s²)/(√(ρ² − s²) + ρ − R) and factors every difference of squares, so
that rounding cannot make a radius negative near the tip or, in (2.4) with r_s = R, a root
imaginary. It is pointed for L ≥ R only; a shorter nose is refused. For the lateral area,
√(1 + r′²) = ρ/√(ρ² − s²), so

    S = 2π∫ r ρ/√(ρ² − s²) ds = 2πρ [L − (ρ − R) arcsin(L/ρ)]                  (2.3)

A sphere of radius r_s with its centre at s on the axis is nearest to the wall along the ray
from the centre of the circle, at the distance ρ − √(s² + (ρ − R)²). It touches when that is
r_s:

    s = √((ρ − r_s)² − (ρ − R)²),   0 < r_s ≤ R                                (2.4)

## 3. Raptor

Known are vacuum thrust F, delivered vacuum impulse I, exit diameter d and chamber pressure
p_c. Thermochemistry (CE, shifting equilibrium, gas only) adds the ideal c*_i and the ideal
vacuum thrust coefficient C_i at the area ratio. Then

    ṁ = F/(g₀ I)                                                               (3.1)
    c* = η_c c*_i                                                              (3.2)
    A_t = ṁ c*/p_c,   A_e = πd²/4,   ε = A_e/A_t                               (3.3)
    η_F = F/(p_c A_t C_i)                                                      (3.4)
    γ:  C_F,vac(γ, ε) = C_i  for a calorically perfect gas                     (3.5)

The flight engine is NP with p_c, A_t, A_e, c*, γ, η_F and Stark's separation law; its
thrust at any chamber pressure p and ambient p_a is

    F(p, p_a) = η_F C_F,vac p A_t − p_a A_e   (attached)                       (3.6)

A set is refused if a number is not positive, if η_c or η_F exceeds one (the engine would
beat equilibrium), or if (3.5) has no root (`heat_capacity_ratio_for_thrust` returns NaN).

**3.1 Chamber pressure.** SpaceX has published one pair, 350 bar with 269 tf at sea level
(X-350BAR), and flies 250 tf. With (3.6) at a fixed throat and p_a A_e = 101,325 Pa ×
1.32732 m² = 13.71 tf:

    p_c = 350 bar · (250 + 13.71)/(269 + 13.71) = 326.5 bar.

Wikipedia has about 330. Taking 350 bar with 250 tf would make the throat 7 % too small.

**3.2 Sea-level engine.** F = 250 tf + p_a A_e = 263.71 tf. SpaceX gives 350 s without saying
where. The ideal value at sea level is 349 s, so it is the vacuum value. O/F = 3.6
(FAA-PEA2022 p. 24; 3.5 to 3.7 in EDA-TOUR). η_c = 0.986 (NASA-EA2019 p. 175, engine of 2019).

**3.3 Thermochemistry.** Liquids at 70 K and 95 K: −33,695 and −56,344 J/kg against the
boiling points (CoolProp 8.1.0). Nothing else enters: pumps and cooling jacket return their
heat to the chamber.

**3.4 Vacuum engine.** Official: 275 tf, 2.3 m, no impulse. Candidates: 378 to 380 s
(EDA-TOUR, 2021), 365.9 to 368.5 s (DLR-2025), 369.6 s with the efficiencies of the sea-level
engine, 376.7 s from the carbon dioxide rates of FAA-EIS39A-C2. Taken: 375 s, ESTIMATE, −10/+5.
Its chamber pressure, 317.8 bar, is what the throat of the sea-level engine needs for its
flow, ESTIMATE.

| Result | sea level | vacuum |
|---|---|---|
| c*_i; C_i | 1850.0 m/s; 1.9391 | 1849.5 m/s; 2.0484 |
| ṁ | 753.47 kg/s | 733.33 kg/s |
| c* | 1824.1 m/s | 1823.6 m/s |
| A_t; ε | 0.0421 m²; 31.5 | 0.0421 m²; 98.7 |
| η_F | 0.970 | 0.984 |
| γ | 1.123 | 1.134 |
| ideal impulse | 365.8 s | 386.3 s |

**3.5 Throttle.** 40 % of thrust (X-THROTTLE, engine of 2020). At sea level that is
(0.4·250 + 13.71)/263.71 = 0.431 of the chamber pressure; in vacuum 0.4.

Installed mass 1720 kg (X-R3SPEC); for the vacuum engine the same, ESTIMATE. Exit to top
plate 2.58 m (GH-DIM) and 4.1 m; exit to centre of mass 1.6 and 2.6 m, ESTIMATES.

## 4. Tanks from their volumes

No usable drawing shows the domes. What is public fixes them anyway: the wall, the upper
dome, and how much each liquid occupies.

**4.1 Ship.** Liquid is split at the mixture ratio r, and the header tanks are filled to one
level f:

    m_CH₄ = m/(1 + r)                                                          (4.1)
    f = m_h/(ρ_O V_O + ρ_M V_M)                                                (4.2)

The headers are taken as spheres (ESTIMATE: nothing public gives their shape). The oxygen
sphere sits as far forward as (2.4) allows, the methane sphere touches it from behind. A main tank of volume V = m/(ρ(1 − u))
with ullage u; A = πR²; a dome of depth d holds ⅔Ad. The methane tank has a dome at both ends,
both bulging outward from it; the oxygen has the same dome below and loses above what the
common dome takes, which has equal depth:

    b_M = V_M/A − 2·⅔d,    x_common = x_forward − b_M                          (4.3)
    x_aft = x_common − V_O/A,   b_O = V_O/A − ⅔d with a flat lid               (4.4)

The flat lid keeps the volume right; the top of the oxygen is wrong only in the last metre and
a half. The aft dome must end above the skirt edge:

    x_aft − d > −h_gimbal, or the propellant does not fit.                     (4.5)

**4.2 Booster.** The oxygen fills the ring between the wall and the methane tube of radius
r_t; A_r = π(R² − r_t²). The common dome hangs into it. Its volume outside the tube:

    ∫_{r_t}^R 2πr d √(1 − r²/R²) dr = ⅔Ad (1 − r_t²/R²)^{3/2} = V_ring          (4.6)

Everything inside the wall, tube included, is one of the two liquids or ullage, and both
tanks are equally full. With H the wall from floor to top and d_f the forward dome:

    φ = (V_O + V_M)/(AH + ⅔A d_f)                                               (4.8)
    h_edge = (V_O/φ + V_ring)/A_r,   flat lid at h_O = V_O/(φ A_r)              (4.7)
    ℓ_t = h_edge − (⅔Ad − V_ring)/(πr_t²),   m_t = ρ_M πr_t² ℓ_t                (4.9)

ℓ_t is the length of tube that holds the methane under the dome. φ > 1 is refused.

| Result | ship (own frame) | booster |
|---|---|---|
| ullage | 0.03 given | 0.0535 found |
| oxygen, main | 1,228,997 kg | 2,856,522 kg |
| methane, main | 340,353 kg | 793,478 kg, of it 133,527 in the tube |
| headers O₂; CH₄ | 23,176; 7,474 kg (98.55 % full) | – |
| edge of the lowest dome or floor | 3.366 m | 0.389 m |
| edge of the common dome | 19.456 m | 44.921 m |
| edge of the forward dome | 28.82 m | 66.989 m |
| header O₂: centre; radius | 46.494; 1.655 m | – |
| header CH₄ | 43.244; 1.595 m | – |

Photographs, not used above: the ring of the ship's common dome lies near 21.8 m height
(±0.5; here 22.0), the aft dome near 6 m (±1.5; here 5.9). The 0.4 m of uncertainty of the
forward dome moves all three together. The place of the headers has the uncertainty of
"sphere" and of their volumes: ±0.5 m.

## 5. Mass model

A stage is a list of frusta of wall and a list of parts (point masses, or rings). The same
list gives the particles of FB and the beam of FM, so the two cannot differ.

**5.1 Parts.** Skin σ = ρ t = 31.36 kg/m².

- *Domes*: shells of the wall's thickness and area

      S = πR²[1 + (q²/e) ln((1 + e)/q)],  q = d/R, e = √(1 − q²)               (5.2)

  (2πR² for q → 1), one ring at 0.57 d from the edge with radius √0.6 R. By quadrature
  (SciPy 1.18.1) the centroid is at 0.564 and 0.579, and the mean square radius 0.600 and
  0.585, for q = 0.5 and 0.42.
- *Headers*: shells, a ring of radius √⅔ r_s: the inertia ⅔ m r_s² of the sphere about the
  vehicle's axis. Across it a flat ring has half of that; the 1,000 kg m² missing for each
  header are 4e-5 of the ship's inertia.
- *Engines*: points at the exit plus the height of the centre of mass.
- *Thrust structure*: 2.55e-4 kg per N of vacuum thrust (Univ. of Maryland ENAE 483, lecture
  8, 2024; ESTIMATE, its data are smaller stages): on the ship 4,042 kg, a ring of radius
  3.2 m at the aft dome's end; on the booster 21,763 kg, a disk (ring R/√2) on the floor.
- *Flaps*: points at the centroid, folded to half their travel, both sides.
- *Tube*: a ring of radius r_t on four Gauss points.
- *Heat shield*: spread over azimuth ±105° of every frustum of the ship, 13.12 kg/m².
- *Payload*: two disks (rings R/√2) at ±(half length)/√3 from the middle of the bay between
  32.9 m and the base of the nose: the inertia of a cylinder that fills it. An empty bay has none.
- *Header propellant* of the stack: two points.

What remains of the dry mass is spread evenly over the wall, because stringers, rings, lines
and systems follow it:

    σ_wall = σ + (m_dry − Σ m_parts − σ S_walls − m_shield)/S_walls             (5.1)

61.8 kg/m² on the ship, 106.3 on the booster (without the truss, which carries only itself).
Parts heavier than the stage are refused. The nose is 8 frusta. On the ship the barrel is
cold between aft and forward dome, on the booster from the floor to the wall top.

**5.2 Particles.** Every frustum is cut into slices of at most 2.5 m, each with two Gauss
points; each point carries four particles on the ring and, where there is shield, seven more
over its reach. The integral of a shape of wave number k over a slice ℓ errs by about
(kℓ)⁴/4320: below 1e-5 for the shapes used.

**5.3 Result.** Ship 126,000 kg, centre 21.34 m above the skirt and 0.118 m to windward (the
shield). Booster 319,000 kg, 29.70 m above its outer exits.

## 6. Slosh

**6.1 Plain tanks** are given to PS with (4.3), (4.4), (4.9) and twelve equal steps of mass
between the least and the greatest. Least: the residuals; 1,000 kg in the booster's upper tank
(a choice; the table needs some liquid). The tube has no slosh coordinate, and
neither have the headers: they are full for most of the flight. In the landing burn that is a
gap (section 15).

**6.2 Ring of oxygen.** PS has no tube. Potential φ = q̇ f(r) cos θ cosh(κz)/(κ sinh κh), wall
condition f′ = 0 at r = r_t and R:

    f″ + f′/r − f/r² + κ²f = 0                                                  (6.1)

Its weak form makes κ² the least value of

    κ² = ∫(r f′² + f²/r) dr / ∫ r f² dr                                         (6.2)

for which Ritz's method takes

    f = Σ c_k r P_k(t),  r = r_m + w t,  −1 ≤ t ≤ 1,  k = 0…13                  (6.3)

The factor r makes f²/r integrable for r_t = 0; the natural boundary condition is f′ = 0. The
two matrices come from 28 Gauss-Legendre nodes, and the lowest pair of the generalized
eigenproblem is κ² and c.                                                         (6.4)

With surface displacement q f cos θ, I = ∫ f r² dr, N = ∫ f² r dr, kinetic energy
½ρπN q̇²/(κ tanh κh) and potential energy ½ρaπN q²:

    ω² = a κ tanh κh                                                            (6.5)

Multiplying (6.1) by r² and integrating gives κ²I = [r f]: the liquid's lateral momentum,
ρπ q̇ [r f]/κ² = ρπI q̇. A mass m_s on a spring with displacement c q has momentum m_s c q̇ and
energy ½m_s c² q̇²; equating both:

    m_s = ρπκ (I²/N) tanh κh                                                    (6.6)

The walls take the force F = ρπI q̈ at a mean height h − tanh(κh/2)/κ, and the floor adds the
moment F/(κ sinh κh). The mass on the spring gives F z_s + m_s a c q = F(z_s + 1/(κ tanh κh)).
With coth x − 1/sinh x = tanh(x/2):

    z_s = h − (2/κ) tanh(κh/2)                                                  (6.7)

For r_t = 0 these are the known results of the cylinder: κR = 1.8412, m_s =
2πρR³ tanh/(1.8412·(1.8412² − 1)). For r_t/R = 1/3, κR = 1.540863517409: slower by 8.5 % than
a cylinder of the same radius.

The vehicle's table is built for a cylinder with the area of the ring, radius √(R² − r_t²) =
4.243 m, so that depth and mass are right. Afterwards every knot of its oxygen gets the ratio
Λ of (6.5) for the ring to the same in the table:

    k → Λk,   c → √Λ c                                                          (6.8)

The slosh mass is left as it is, 135.0 t where (6.6) gives 130.0 t; its station likewise.

**6.3 Damping.** 0.01. With PS, `ring_baffle_damping` (Miles), rings every 1.83 m (one per
ring of the hull) and a wave of 0.45 m, a tenth of the radius: mean over the levels between
two rings

| ring width | 0.05 | 0.10 | 0.15 | 0.20 | 0.30 m |
|---|---|---|---|---|---|
| ζ | 0.0010 | 0.0029 | 0.0053 | 0.0081 | 0.0145 |

so 0.01 stands for rings about 0.23 m wide. Between two rings the damping varies fivefold.
NASA's example vehicle just keeps its margin with 4.8 % (NTRS 20170005394). No ring of
version 3 is public.

## 7. Outer surface

**7.1 Strips.** Cylinder in strips of at most 4.8 m, nose in 8; halving them changes loads by
less than 1 %. End faces: the skirt (with the engines at x = 0 as its plume source); the
booster alone also its flat top. `stagnation_point` is None: SA's stagnation point belongs
to a nose in the stream, and the ship enters broadside. Heating is left to the caller. The
static loads below are without exhaust.

**7.2 Flaps.** The hinge is the line of the table at its azimuth. The foot of the
perpendicular from the centroid c of the extended flap (deflection zero) on the hinge from a to
b, in the plane (height, radius):

    foot = a + ((c − a)·(b − a)/|b − a|²)(b − a),  distance = |(c − a) × (b − a)|/|b − a|   (7.2)

Hinge axis (forward − aft) times the side, +1 for the flap on −y; chord = direction of the
plane azimuth less its part along the hinge; reach as given; span = area/reach. With that
sign

    a positive deflection folds both flaps toward leeward, −z.                  (7.1)

**7.3 Booster.** The truss is taken as closed: 3.0 of the 69.6 m of its strips. An open truss
catches less, so the crossflow force is too large by at most 4 %.

**7.4 Entry.** Moment about the centre of mass over angle of attack α, velocity V(cos α, 0,
sin α); stable where it falls through zero. 65 km, 6 km/s, 170.65 t, centre at 22.57 m
(26.9 m behind the nose; DLR-2025 assumes 25):

| flaps forward/aft | 40/40° | 20/60° | 0/80° | 80/0° |
|---|---|---|---|---|
| trim at 6 km/s | 36° | 60° | 90° | 20° |
| at 5 km, 100 m/s | 59° | 80° | 94° | none |

The middle of the travel does not hold the ship at its entry angle of 55 to 70°; folding the
aft pair does. At 70° with 40/40 the resultant acts 2.6 m behind the centre of mass. In
flight in this library's simulation the flaps hold 60° to 0.2° (test).

*Where the loose propellant is.* The table has the residuals at the bottoms of the main tanks,
where the simulation keeps the liquid of every tank. In the fall it is not there. Between
α = 30 and 90° the air pushes the ship aft (F_x < 0; at 60° with 20/60 |F_x/F_z| = 0.086), so
free liquid runs *forward*, and to windward: its surface is normal to the load, tilted by 5°
against the axis, 1.4 m over the 16 m of the oxygen tank. The limits are liquid at the bottoms and
liquid 1 m behind the common dome's edge and 0.5 m ahead of the forward dome's edge:

| in the main tanks | at | mass | centre | trim 40/40 | 20/60 | 0/80 |
|---|---|---|---|---|---|---|
| nothing | – | 156.65 t | 24.03 m | 27° | 41° | 56° |
| 14 t | bottoms | 170.65 t | 22.58 m | 36° | 60° | 89° |
| 14 t | forward ends | 170.65 t | 23.83 m | 28° | 44° | 60° |
| 70 t (9.3) | bottoms | 226.65 t | 18.30 m | 109° | 146° | 168° |
| 70 t | forward ends | 226.65 t | 23.04 m | 34° | 55° | 79° |

The flaps hold 60° in every row that puts the liquid forward, and with 70 t at the bottoms in
none. Which row is true is not public. A study of the entry must place this liquid itself:
as a payload mass where it settles, with the main tanks at their least.

## 8. Structure

**8.1 Beam.** Sections of FM for a thin shell of the skin times the stiffness factor; the
truss with the skin's section (ESTIMATE: nobody has published it). Line mass from section 5;
rotary inertia ½m′r². Radius for the stiffness at least 0.5 m (the last metre of the nose
would have none), for the mass at least 1 mm. Parts become point masses; parts within 2 m of
the first of a group become one, keeping mass, first moment and inertia, because every point
mass is a node. A part behind the first wall (the booster's engines) is put on the edge with
the added inertia m d².

**8.2 Liquid.** Columns of FM in the wall, bottom ⅔ of the dome depth below its edge, so the
volume is right; bottom stiffness of FM's hemisphere. Around the tube the hull gives way over
its whole circumference, but only the ring of area A_r is there to use the space:

    1/K_e = 1/K + (A/A_r) 2R(1 − ν²)/(E t),   ν_e = ν A/A_r                      (8.2)

It is FM's (25) with the wall's opening 2ε_θ A spread over A_r instead of A; the force in the
wall, 2νAp = 2ν_e A_r p, stays FM's (26). The tube has liquid on both sides: its hoops are
taken as rigid against the oxygen, and it does not couple to the vehicle's wall (ν_e = 0 for
the methane in it).

**8.3 Shapes.** Coordinates: (y, z) of the first free-free bending mode, (y, z) of the second,
the first axial mode, then (y, z) of slosh in every main tank. Both bending pairs of the
stack come from the loading with 60 % of the booster's propellant (ship full); of a stage
alone from 40 % of its propellant (the booster from 40 % of what it keeps for the return).
Behind the first wall the shapes go on along their tangent.

Exact beam (elements of at most 20 m; 4 m change the first three frequencies by 8e-5, 4e-4,
3e-3) against the vehicle's shapes:

| booster propellant | 100 | 80 | 60 | 40 | 20 | 10 | 5 % |
|---|---|---|---|---|---|---|---|
| 1st bending, exact | 0.673 | 0.742 | 0.819 | 0.893 | 0.971 | 1.012 | 1.034 Hz |
| 2nd | 1.57 | 1.67 | 1.85 | 2.11 | 2.48 | 2.85 | 2.99 Hz |
| with the assumed shapes | 0.682 | – | – | – | – | 1.034 | – |

Assumed shapes are 1 to 3.5 % high in the first mode. Most of that is not the shapes: FB's
liquid turns less near its ends than a column does (J of the stack 5.95e9 against 6.00e9 kg m²
in the beam). Of the loadings tried as reference none is better than 60 % by more than 0.5 %
in the first mode and 3.6 % in the second, over the whole burn. Axial mode at lift-off 1.78 Hz
in the beam, 1.91 Hz with the shapes.

Alone, with the assumed shapes: booster 3.7 to 4.2 Hz, ship 4.8 to 8.0 Hz with payload and 4.9
to 9.4 Hz without. The full ship with payload is 9 % above the beam (4.44 Hz): its shapes
belong to 40 % of the propellant, and at these frequencies no loop is near.

Check: Saturn V, 10 m by 110 m and half as heavy, had about 1 Hz (NASA CR-1539 I). Starship
is as slender and heavier: 0.7 to 1.0 is plausible. Slosh at lift-off: 0.35 Hz. NASA's example
of a launch vehicle has a wave near 0.35 Hz too (NTRS 20170005394).

**8.4 Precision.** FM's modes do not come out in single precision and are refused there
(`LostToRoundOff`). Data, tanks, masses and engines do. Build vehicles in double precision.

**8.5 Slope products.** SF needs S_ij(x) = ∫₀ˣ v_i′v_j′ + w_i′w_j′ with the slope of the
displaced axis, not the rotation of the sections: shear lies between them.

## 9. Vehicles

**9.1 Stack.** N = 13: two bending modes in both planes, one axial, slosh in four tanks.

| Tank | liquid | coordinates | feed |
|---|---|---|---|
| 0 | booster O₂, ring | 5, 6 | all engines |
| 1 | booster CH₄ over the dome | 7, 8 | main |
| 2 | tube | none | landing |
| 3, 4 | ship O₂, CH₄ | 9…12 | – |

The way back begins with 86 t of methane, less than the 134 t of the tube: the tank above runs
dry *before* cut-off, about nine seconds earlier at full thrust. A phase that flies on main feed
must end there and go on with the landing feed, or the engines starve.

Engines in the order of the table 1.2; header propellant and payload belong to the structure.
Origin of the ship at the truss top plus its gimbal height, 72.569 m. Surfaces: grid fins, then
forward −y, +y, aft −y, +y.

**9.2 Stages alone**, N = 9: 0…4 as above, slosh in the two main tanks at 5…8. Booster: tanks 0
to 2 as above. Ship: main tanks 0, 1; headers 2, 3 as spheres without slosh, used by the
landing feed; with or without payload. The ship sits on its own frame, engines first the three
that gimbal.

Load stations: 32 from the lowest particle to the tip.

**9.3 Budgets.** Lift-off 5,795 t with 100 t of payload; with the 36 t flown 5,731 t, against
5,740 to 5,850 t from the webcasts (rated thrust over the acceleration in WEBCAST-FR). 8,250 tf
against 8,240 official: T/W 1.42.

Kept for the return: 330 t beyond the residuals. The webcasts of Flights 12 to 16 imply 310 to
355 t.

Velocity (Sutton 4-6), booster with a mean impulse of 345 s over the climb, ship with the
thrust-weighted 362.3 s:

    booster, 36 t payload:  3,383 ln(5731/2447) = 2,879 m/s
    seen: 1,586 to 1,667 m/s at cut-off + 1,049 to 1,071 gravity + 20 drag = 2,650 to 2,760

The rest, 120 to 230 m/s, fits a booster that kept more propellant than 330 t. Ship:

    3,553 ln(1762/310) = 6,170 m/s,  seen 5,700 from staging to cut-off.

**The masses do not close with 14 t of residuals.** The webcasts imply 295 to 325 t at the
ship's cut-off. Dry mass, payload, header propellant and residuals make 207 t. The gap has a
public explanation: by FAA-EA2024 p. 13 the ship vents most of what is in its main tanks during
the coast and still comes down with about 70,000 kg in them, besides the header tanks (the same
70 t in FAA-DEA2026 p. 88, there as an upper bound). So more than 70 t were left at cut-off:
with 70 t the ship has 263 t, and the webcasts ask for 102 to 132 t in the main tanks. A dry
mass off by DLR's 15 t or a thrust below the rating would shift that. The data keep the 14 t,
which is what cannot be burnt; end a burn earlier to fly such a mission.

## 10. The pitch plane

**10.1 Motion.** Thrust and velocity near the axis, gravity's lateral part a steady trim.
With θ the pitch of the body and q the coordinates that bend or slosh in this plane, a point of
the axis at x moves by Z_O − xθ + φ(x)q. Body z is Ẑ + θX̂, so an accelerometer at O feels

    α_z = Z̈_O − g_Z + aθ,    a = (T − D)/m.

Force on every particle is m_k(α_z − x_k θ̈ + φ_k q̈) along z and m_k a along x; moment about O,
M_y = Σ(z f_x − x f_z); virtual work on q. With s for d/dt, S_i = Σmφ_i, H_i the rotation
integrals of FB, M_ij, and C, K, G of SF:

    (m)α_z       − m x̄ s²θ            + S_j s² q_j                       = F_z            (10.1)
    (−m x̄)α_z   + J_O s²θ             + (H_j s² + a S_j) q_j             = M_y            (10.2)
    (S_i)α_z     + H_i s²θ + [M_ij s² + C_ij s + K_ij − aG_ij + k̂ a δ_ij] q_j = Q_i        (10.3)

k̂ a is the slosh spring, its damping scaled as in PS. The axial mode is left out: only the
heat shield couples it, weakly. So is the inertia of the nozzles, "tail wags dog".

**10.2 Engines** at x_e, slope φ′_e and displacement φ_e there, S_ij(x_e) of SF, all with thrust
T, those that turn with T_g; with ℓ = (1, −x_e, φ_e):

    K[row][j] −= T φ′_e,j ℓ_row,   K[1][j] −= T φ_e,j,   K[i][j] += T S_ij(x_e)             (10.4)
    b[row] = −T_g ℓ_row   per rad of gimbal pitch δ                                        (10.5)

**10.3 Air.** Body w = Ż_O + Vθ, so

    α = θ + (α_z − aθ)/(sV).

Each strip, face and surface has slopes of force and moment about its station, central
differences with ±1e-3 rad. Its local angle is α − φ′q:

    (row) += (N_α ℓ_row + M_α τ_row)(α − φ′_j q_j),  τ = (0, 1, −φ′)                       (10.6)

on the right side. Left out: aerodynamic damping, N_α(x_p − x̄)²/(JV) = 0.012 1/s at the
greatest dynamic pressure, against the 2ζω_n = 0.9 1/s of the controller; and the moment of
the drag on the bent body, whose drag (2.2 MN there) is 3 % of the thrust. Measured by
linearizing the simulation there (C++ test): the columns of (10.1) for angle of attack, gimbal
and slosh agree to 1e-3; the drag lowers the first bending frequency by 0.5 %, and the air adds
40 % to the 0.5 % of structural damping of that mode. Without air all columns agree to 1e-3
once the vehicle is linearized about the compression by its thrust.

**Controller.** TV's quaternion feedback on one axis, a low-pass and the gimbal, with
θ_m = θ − Σφ′_i(x_s) q_i at the sensor, μ_c the pitch acceleration of the rigid vehicle per rad:

    δ = (ω_n² + 2ζω_n s)/μ_c · F_lp(s) · e^{−1.5 T s} · 1/((s/ω_a)² + 2ζ_a s/ω_a + 1) · θ_m  (10.8)

T is the period: one for the computation, half for the hold. A positive δ pitches the vehicle
down, so the loop gain is L = C(s) G(s) with C the factor of θ_m in (10.8) and G = −θ_m/δ of the
vehicle, from (10.1) to (10.6). Poles of the closed loop in the right half plane, by the
argument principle: with

    P(s) = s^e det D(s) (1 + L(s)) / (s + 1)^{2(n−1)+e},  e = 1 in air, 0 without            (10.9)

which has no poles on the right (those of L are zeros of det D) and is constant at infinity,
Z = −(1/π) Δarg P over ω from 1e-5 to 1e4 rad/s, 16,000 steps equal in the logarithm. Margins
from 4,000 steps between 0.01 and 100 rad/s; a mode with half a percent of damping spans about
ten of them. Goal: 6 dB and 40° (NASA SP-8036, p. 27). An airspeed that is not positive, a gain
that is not a positive number, and a loop whose phase cannot be computed are never reported as
stable: the first two are refused, the last counts every pole as unstable.

**10.4 Designs.** SpaceX has published none. Lift-off and cut-off come from a search
(SciPy 1.18.1, differential evolution) for the best worst case of eight variants: payload 0, 36,
100 t; sensor 50 to 65 m; slosh damping 0.5 to 1 %; stiffness 0.85 to 1.25. At the greatest
dynamic pressure that search traded 14° of nominal margin for robustness, so the design for the
nominal vehicle stays. The others are the slowest that serve, found by sweeps over the burn. All
rounded. T = 20 ms.

| Phase | ω_n | ζ | corner, ζ of the filter | a | μ_c | phase margin | gain up | down |
|---|---|---|---|---|---|---|---|---|
| lift-off | 0.30 | 0.72 | 1.5, 0.43 | 14.0 | 0.247 | 47° | 7.6 dB | – |
| greatest dynamic pressure | 0.60 | 0.75 | 4.5, 0.65 | 20.2 | 0.292 | 44° | 6.7 dB | 6.4 dB |
| before cut-off, 10 % full | 0.30 | 0.65 | 9.0, 1.2 | 34 | 0.748 | 53° | 20 dB | – |
| booster alone | 0.60 | 0.80 | 12, 0.8 | 21–49 | 0.85–1.8 | ≥ 42° | ≥ 13 dB | – |
| ship, ascent | 0.30 | 0.70 | 12, 0.8 | 9–90 | 0.67–2.1 | ≥ 53° | ≥ 6.5 dB | – |
| ship, landing | 1.0 | 0.80 | 20, 0.7 | 17–46 | 1.3–3.3 | ≥ 55° | 14.7 dB | – |

- *Lift-off* turns the first bending mode by the filter's half turn (corner below it) instead
  of keeping its gain down. The design holds 47° and 7.6 dB from full to 10 % full without air.
- *Greatest dynamic pressure*: 462 m/s at 11 km, 38.9 kPa, Mach 1.57, 55.7 % of the booster's
  propellant. The air turns the stack over: normal force 1.75e7 N/rad at 91.7 m, centre of
  mass 49.1 m, μ_α = 0.134 1/s² against μ_c = 0.292. The extended aft flaps make 46 % of the
  normal force.
- *Sensor.* At 60 m the slope of the first bending mode is near zero. At 45 or 105 m the same
  gains are unstable in some phase.
- **The two waves of the ship.** Both main tanks are as wide as the hull and deep, so oxygen
  and methane slosh with one frequency, √(0.409a). With either liquid frozen, ω_n = 1 rad/s is
  stable from 97 to 50 %. With both it is unstable between 91 and 67 % of the propellant without
  payload, and near 90 % with it. The ascent design therefore runs at 0.3 rad/s. With 2 % of
  slosh damping 0.5 rad/s keeps 60°.

**10.5 Free modes and the step.** For the step of the simulation, all of FB's mass matrix, six
rigid motions and the elastic coordinates, liquid frozen, no thrust:

    det(K − ω²M) = 0                                                                      (10.7)

The classical Runge-Kutta method is stable for ωh < 2.8. Highest frequencies, drained: stack
46, booster 88, ship 267 rad/s (233 with full headers, 191 with payload as well). At a control
period of 0.02 s one step does for stack and booster, **two for the ship**. Flown with one, the
ship with payload blew up within 0.22 s; the simulation reports a singular mass matrix.

## 11. Tests

Masses, volumes, centres: tank volumes slice by slice; masses of beam, vehicle and data agree;
centre of mass and inertia against the beam's line masses; particles against fine grids; domes
against quadrature, sphere, disk; payload against a cylinder; engines, header shells, tube and
tiles against their closed forms; the dry beam's inertia against the particles; the beam's
stiffness against a thin tube; the ring of oxygen against (8.2) by its volumes. Thrust and flow: 250 and 275 tf,
350 s, 350 bar with 269 tf, 40 % throttle, one throat for both engines, T/W, burn times against
the webcasts, velocities. Slosh: the ring against Bessel functions (SciPy 1.18.1), the thin
ring, the cylinder of PS, an initial value problem across the ring (C++); damping against Miles;
frequencies. Structure: shapes alike in both
planes, rigid extension, S(x) against sums, frequencies against the exact beam over the burn,
element length, highest frequency against two closed forms. Air: flaps fold to leeward, strips
short enough, symmetric load, trim angles, centre of pressure, normal force of the rigid and
of the linear model. Loop, thrust without drag: agreement with TV's planar vehicle; an
unstable rigid vehicle and margins in closed form; pole count against Hurwitz; the pitch plane
against the simulation linearized by differences, with and without air and
with the engines 20 m ahead of O, where S_ij(x_e) of (10.4) is not zero (C++); poles cross at the
margins (C++); margins of every design over its burn; the
pair of waves against either one frozen. Flight: the stack climbs 30 s and settles, speed against
the rocket equation; gains that the linear model calls unstable shake the stack; flaps hold the
ship at 60° at 6 km/s and slow it by the drag of the rigid ship; the booster brakes on three
engines from the tube. Refusals of bad data and loadings; single precision for the data.

## 12. Estimates and what hangs on them

First bending at lift-off / 55.7 % / 10 %, and margins of the three stack designs (phase, gain
up), as changed; the base row is 0.682/0.854/1.034 Hz, 47° 7.6 dB / 44° 6.7 dB / 53° 20 dB.

| Estimate | Range tried | Effect |
|---|---|---|
| skin stiffness factor 1 | 0.8 | 0.610/0.764/0.925 Hz; max q 30°, 5.5 dB |
| | 1.3 | 0.778/0.974/1.179 Hz; margins as base |
| wall 3.97 mm | 3.6 mm | 0.649/0.814/0.985 Hz; max q 38°, 6.2 dB |
| structural damping 0.005 | 0.002, 0.01 | max q 42 to 44°; else none |
| slosh damping 0.01 | 0 | lift-off 6 unstable poles, max q 2, burnout 2 |
| | 0.005 | max q 5.0 dB |
| | 0.03 | max q 7.2 dB |
| sensor 60 m | 45 m; 105 m | unstable at lift-off and max q; unstable at max q |
| | 68 m | max q 34°, 2.5 dB |
| gimbal 30 rad/s | 15 | max q 42°, 5.8 dB |
| control period 20 ms | 40 | max q 43°, 6.0 dB |
| ship dry 126 t | 141 t | 0.680/0.850/1.026 Hz; margins as base; −160 m/s |
| booster dry 319 t | 274, 364 t | burnout 1.049, 1.020 Hz; ∓34 m/s |
| payload 100 t | 36 t | 0.699/0.886/1.091 Hz; margins as base |
| forward dome of the ship 31.4 m | ±0.4 m | 0.3 % of frequency |
| vacuum engine 375 s | 365; 380 s | −90; +45 m/s for the ship |
| kept propellant 330 t | +50 t | −67 m/s |
| ullage, dome depths, header volumes | – | move domes and headers by tenths of a metre |
| places of ship engines, centre of mass of engines, thrust structure, truss, fins, flaps | – | centre of mass by centimetres |
| **centre of mass of the entering ship** | ±1 m | trim with 20/60: 46° or 80° instead of 60° |
| residuals of the ship 14 t | 0; 70 t | centre 24.0 m, trim 41°; 18.3 m, 146° |
| **their place on entry, tank bottoms** | forward ends | 14 t: trim 44°; 70 t: 55°. Section 7.4 |
| payload on entry 0 | 36 t; 100 t | trim 38°; 25°: with 100 t the flaps cannot hold 60° |
| crossflow drag at low speed, SA's least certain number | – | a dispersion factor of its own in SF |
| largest folding 80°, lags and rates of flaps | – | bounds of the trim, speed of the answer |
| gains | – | section 10.4 |
| throttle lag, minimum throttle, temperatures of the liquids, wall temperature | – | small in what is tested here |

Strongest: the centre of mass at entry (with it the amount and place of loose propellant), the
sensor's place, and slosh damping. The first
decides whether the flaps can fly the ship at all, the others whether the stack's loop is
stable.

## 13. Constants and choices

| Value | Meaning |
|---|---|
| 2.5 m, 2 points, 4, 7, 8 | slices, Gauss points, particles on a ring, across the shield, frusta of the nose |
| 0.57, 0.6 | dome centroid, mean square radius, section 5.1 |
| 20 m; 2 m; 0.5 m; 1 mm | longest element; neighbours merged; radius of the nose for stiffness, for mass |
| 14, 28 | Ritz terms, nodes: root to 2e-12 at r_t/R = 1/3. A thinner tube bends the wave like r_t²/r near it: 6e-6 at 0.09, at worst 1.5e-4 near 0.02 |
| 4.8 m, 8 | strips of the cylinder, of the nose |
| 0.5°, 40 bisections | grid and refinement of trim |
| 0.6, 0.4 | reference loadings |
| 1000 kg | least methane over the common dome |
| 32 | load stations |
| 1e-3 rad | step of aerodynamic slopes |
| 4000; 4 × 4000, 1e-5 to 1e4 rad/s | samples of margins; of the argument |
| 1e-6 of the length | slack at the tip |

## 14. Disagreements and errors found

- The research's station table for the ship (domes, headers, gimbal plane at 3.2 m) was read
  from the cutaway that this module does not use. All were computed again (section 4).
- Its top of the booster's methane wall (65.85 m) contradicts its own truss of 3.0 m; 69.3 m
  is used.
- The masses of the webcasts and of DLR differ by about 100 t at the ship's cut-off if only the
  14 t of FAA-WR2023A stay in the main tanks. FAA-EA2024 has more than 70 t there, 9.3. An
  earlier version of this note had overlooked that and called the gap unexplained.
- The code took the roots of (2.2) and (2.4) from differences of squares. With a fused
  multiply-add, which compilers use unless told not to, a sphere as wide as the hull gave NaN.
- Without an airspeed the linear model gave NaN, and its count of unstable poles then came out
  as zero. A payload of zero was refused by the beam. Both are mended.
- Humble's ullage of 1 to 3 % and his example with 10 %; Sutton 3 to 10 %.
- The "350 s" of Raptor has no place in the source; at sea level it would beat equilibrium.
- FAA-EIS39A describes engines of 2.94 MN in its noise report and of about 2.45 MN in its air
  quality appendix.

## 15. Not modelled

Boostback in any form; reaction jets (no thrust is public; the vehicles have none); slosh in
the headers and the tube; liquid that leaves the bottom of its tank, as on entry (7.4);
nozzle inertia; truss loads and separation loads; stringers; local
shell modes; plume loads on the ship at staging; heat flux (no stagnation point: broadside
entry). For Mars, use `Planet::mars().with_level_flattening()`; altitudes are then above the
level ellipsoid, 190 m less than above the areoid. No Mars gust spectrum is public.
