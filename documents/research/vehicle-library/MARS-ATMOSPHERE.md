# Mars atmosphere: data for a flight model, from -8 km in Hellas to 400 km

Research note of 2026-12-25; all pages accessed that day. Every number carries a source key such as [S1]; section 16 gives url, title and date.

Confidence labels: **official** (printed by an agency or an instrument team), **figure** (read by me, by pixel, from an official drawing), **estimate** (computed or chosen by me; the script is named). No number comes from a news outlet.

Units: 1 mbar = 100 Pa, 1 kg/km3 = 1e-9 kg/m3, 1 particle/cm3 = 1e6 per m3. Altitude is above the MOLA areoid unless stated. Ls is solar longitude, the season angle: 0 at the northern spring equinox, 90 at the northern summer solstice. F10.7 is the Sun's radio flux at 10.7 cm, in 1e-22 W/(m2 Hz). VL1 and VL2 are Viking 1 and 2, MPF is Pathfinder. MAVEN is NASA's upper-atmosphere orbiter and NGIMS its mass spectrometer.

## 1. What to use

1. **Below 100 km:** the COSPAR northern-hemisphere mean [S1, S3], the published standard that Mars-GRAM still prints its departures from, moved to the MOLA areoid. Twelve temperature nodes and one base pressure reproduce its density to **0.24 % rms and 0.44 % at worst** (section 5).
2. **100 to 400 km:** 41 nodes of temperature, molar mass and density, from a diffusive-equilibrium model fitted to MAVEN mass-spectrometer densities (section 6). Do not use COSPAR above about 115 km. It has 245 K at 140 km (its own datum), where the two Viking entries measured 166 and 135 K [S8].
3. **Season:** multiply pressure and density by f(Ls), which runs from 0.935 to 1.221 (section 7). It cuts the scatter of eight measured entry profiles about the reference **from 10-11 % to 5-7 %** between 15 and 25 km, and brings their mean ratio there from 1.05 to 1.00.
4. **Dispersions:** the 1-sigma table of section 9. The errors run through the whole profile (e-folding length about 90 km); they are not altitude noise.
5. **At the joint, 100 km,** both parts give 139.0 K, 43.49 g/mol, 1.2115e-7 kg/m3 and 3.2195e-3 Pa.
6. **One column only.** The reference has no latitude and no local time. Work for a given site and season needs the Mars Climate Database or Mars-GRAM; neither was run here.

## 2. Altitude datums

| Datum | Definition | Relation used here | Source, confidence |
|---|---|---|---|
| MOLA areoid | equipotential of gravity plus rotation, mean equatorial radius 3396.000 km, W0 = 12652804.7 m2/s2 | zero of this note | [S30] official |
| 6.1 mbar ellipsoid (Viking, COSPAR) | 3393.4 by 3375.7 km | z_MOLA = z_COSPAR - 2.08 km | radii [S2] official; shift: 2.134 km at Viking 1, 2.031 km at Viking 2, from landed radius and areoid (`areoid.py`), estimate. The published site altitudes carry +-0.24 and +-0.32 km [S8] |
| IAU ellipsoid | 3396.19 by 3376.20 km, 1/f = 169.89 | not a level surface | [S32] official |
| level ellipsoid of the library contract | a = 3396.19 km, 1/f = 190.994 | on average 190 m above the areoid (zonal means 37 to 253 m, extremes -1185 and +924 m) | `areoid.py`, estimate |

- **For the code:** altitude above the level ellipsoid is z_MOLA - 190 m. Lower every node by 190 m, or accept an error of about 2 % in density. Both columns are in the CSV files.
- `areoid.py` sums the GMM-3 field [S31] to degree 60. Its W0 is 1.6 m2/s2 (0.4 m) from the published value, and its radii are within 32 m of four radii printed by Mars-GRAM.
- The reference has 6.1 mbar at -1.63 km and 5.26 mbar at zero. Smith and Zuber give -1.6 km and 5.2 mbar at Ls 0 [S29], official. The landers imply 11 % more pressure at zero; see section 13.

## 3. Planetary constants

| Quantity | As stated | SI | Source, confidence |
|---|---|---|---|
| GM, Mars alone, **use** | 42828.372854187757 km3/s2; formal sigma 1.62e-5, authors advise 3 times that | 4.2828372854187757e13 m3/s2 | [S31] official |
| GM, Mars alone, DE440 | 42828.37362069909 km3/s2 | 4.282837362069909e13 m3/s2 | [S33] official; differs by 2e-8 |
| C20, fully normalized, at 3396.0 km | -8.7502113235452894e-4 | same | [S31] official |
| J2 = -sqrt(5) C20, at 3396.0 km | 1.9566067337e-3 | same | computed |
| J2 at a = 3396.19 km, **use with that radius** | 1.9563878149e-3 | same | computed, times (3396.0/3396.19)^2 |
| Equatorial and polar radius | 3396.19, 3376.20 km | 3 396 190, 3 376 200 m | [S32] official |
| Volumetric mean radius | 3389.5 km | 3 389 500 m | [S34] official |
| Rotation, sidereal | 350.891982443297 deg/day | 7.088218070e-5 rad/s; one turn in 88 642.66 s | [S32] official |
| g0 = GM/R_mean^2 | | 3.727866 m/s2 | computed |

## 4. Source profiles

| Source | Holds | Datum as published | Molar mass, g/mol | Stated uncertainty | Confidence |
|---|---|---|---|---|---|
| COSPAR northern mean [S1, Table 5.1.1, p. 21]; 5 km steps rebuilt from the departures printed by Mars-GRAM [S3, app. C] | T and density, -5 to 195 km | 6.1 mbar ellipsoid | 43.49 reproduces it | envelopes, section 9 | official; rebuilt values within 0.2 % of the printed ones |
| Viking 1 and 2 entry, 1976 [S8] | T, p, density; surface to 120 km, and 128 to 200 km from the mass spectrometer | 6.1 mbar ellipsoid | 43.49 below 100 km | density 1 % below 90 km, about 10 % above; pressure 0.085 mbar absolute | official |
| Pathfinder 1997 [S9] | T, p, density | above landing site, radius 3389.72 km | in file | 3 sigma, in file | official |
| Spirit and Opportunity 2004 [S10] | T, p, density | radial distance | not in file | 1 sigma, in file | official |
| Phoenix 2008 [S11] | T, p, density | above landing site at -4131 m MOLA [S23] | not in file | 1 sigma, in file | official |
| Curiosity 2012 [S12] | T, p, density | radial distance | not in file | 1 sigma, in file | official |
| InSight 2018 [S13] | T, p, density | radial distance | 44.0; I rescaled T to 43.49 | standard deviation, in file | official |
| Mars-GRAM 2010 sample, Ls 97, 16.5 h, F10.7 = 68, dust 0.30 [S3, app. C] | T, p, density, species, 1 sigma, -5 to 195 km | MOLA areoid | 43.26 at -5 km, 43.45 at 80 km, 41.76 at 85 km | section 9 | official |
| MAVEN NGIMS regression, 2015 to 2020 [S20, Table 1] | CO2, N2, O, Ar, 180 to 275 km | altitude above the planet | by species | 27-day means | official |

The eight entries, on one grid in `entry_profiles_1km.csv`:

| Entry | Date | Latitude | Longitude east | Ls | Local true solar time, h | Data from, km | to, km |
|---|---|---|---|---|---|---|---|
| VL1 | 1976-07-20 | 22.3 | 312.1 | 97.0 | 15.7 | -3 | 118 |
| VL2 | 1976-09-03 | 47.7 | 134.3 | 117.6 | 9.5 | 24 | 108 |
| MPF | 1997-07-04 | 19.1 | 326.6 | 142.7 | 2.9 | 6 | over 130 |
| Spirit | 2004-01-04 | -14.5 | 175.4 | 327.7 | 14.2 | 6 | 117 |
| Opportunity | 2004-01-25 | -2.0 | 354.4 | 339.1 | 13.1 | 5 | 121 |
| Phoenix | 2008-05-25 | 68.2 | 234.2 | 76.7 | 16.4 | 10 | 128 |
| Curiosity | 2012-08-06 | -4.6 | 137.4 | 150.7 | 15.5 | 8 | 129 |
| InSight | 2018-11-26 | 4.5 | 135.6 | 295.7 | 13.4 | 7 | 101 |

Local time is computed with NASA's Mars24 algorithm [S40] (`entry_table.py`); it gives 13.4 h for InSight, whose archive says 13.48 h.

Viking surface values [S8, Table 3], official: Viking 1 762 Pa, 237.3 K, 0.01680 kg/m3 at 22.3 N, 16:13 local time; Viking 2 782 Pa (the text recommends 781), 225.6 K, 0.01813 kg/m3 at 47.7 N, 09:49. Lapse rates in the lowest 4 km: 3.7 and 0.97 K/km.

## 5. Reference profile, -8 to 100 km

Hydrostatic ideal gas, M = 43.49 g/mol (Seiff and Kirk's value [S8]), R = 191.181 J/(kg K). Temperature is linear between nodes in geopotential altitude H = R z/(R + z), with R = 3 389 500 m and g0 = 3.727866 m/s2.

**Base: 1092.0 Pa at z = -8000 m, H = -8018.93 m, T = 214.0 K; density 2.669e-2 kg/m3.**

| z above MOLA areoid, m | z above level ellipsoid, m | H, m | T, K | p, Pa | density, kg/m3 |
|---|---|---|---|---|---|
| -8000 | -8190 | -8018.93 | 214.0 | 1092 | 2.6691e-2 |
| -2080 | -2270 | -2081.28 | 214.0 | 635.71 | 1.5538e-2 |
| 2920 | 2730 | 2917.49 | 213.0 | 402.703 | 9.8892e-3 |
| 7920 | 7730 | 7901.54 | 205.0 | 252.938 | 6.4538e-3 |
| 17920 | 17730 | 17825.76 | 188.3 | 94.4907 | 2.6248e-3 |
| 27920 | 27730 | 27691.90 | 175.0 | 32.7516 | 9.7892e-4 |
| 37920 | 37730 | 37500.46 | 162.4 | 10.535 | 3.3932e-4 |
| 47920 | 47730 | 47251.96 | 152.2 | 3.14391 | 1.0805e-4 |
| 57920 | 57730 | 56946.89 | 144.2 | 0.877715 | 3.1838e-5 |
| 67920 | 67730 | 66585.73 | 139.5 | 0.233274 | 8.7468e-6 |
| 77920 | 77730 | 76168.98 | 139.0 | 0.0609634 | 2.2941e-6 |
| 100000 | 99810 | 97134.26 | 139.0 | 0.00321952 | 1.2115e-7 |

- **Temperatures** are those printed by COSPAR [S1], official, with one exception. The printed table has 10 km steps, and the 213.0 K node at COSPAR 5 km comes from the 5 km densities by hydrostatics (estimate). Without it the temperature there would be 3.5 K too low.
- **The base pressure** is a least-squares value (estimate). It gives 635.7 Pa at the COSPAR zero, where NSSDCA quotes 6.36 mb [S34].
- **Hellas:** the source table ends at -7.1 km. The last 0.9 km down to -8 km is an isothermal extension.

Residuals, model against source table (`reference_lower.py`). An independent numerical integration agrees with the closed form to 2e-10 (`check_hydrostatics.py`).

| z, km | density, source | density, model | residual, % | T, source, K | T, model, K |
|---|---|---|---|---|---|
| -7.08 | 2.4500e-2 | 2.4536e-2 | +0.15 |  | 214.00 |
| -2.08 | 1.5500e-2 | 1.5538e-2 | +0.25 | 214.0 | 214.00 |
| 2.92 | 9.8996e-3 | 9.8892e-3 | -0.10 |  | 213.00 |
| 7.92 | 6.4700e-3 | 6.4538e-3 | -0.25 | 205.0 | 205.00 |
| 12.92 | 4.1709e-3 | 4.1526e-3 | -0.44 |  | 196.64 |
| 17.92 | 2.6300e-3 | 2.6248e-3 | -0.20 | 188.3 | 188.30 |
| 22.92 | 1.6193e-3 | 1.6163e-3 | -0.18 |  | 181.64 |
| 27.92 | 9.8000e-4 | 9.7892e-4 | -0.11 | 175.0 | 175.00 |
| 32.92 | 5.8202e-4 | 5.8162e-4 | -0.07 |  | 168.69 |
| 37.92 | 3.4000e-4 | 3.3932e-4 | -0.20 | 162.4 | 162.40 |
| 42.92 | 1.9395e-4 | 1.9310e-4 | -0.44 |  | 157.29 |
| 47.92 | 1.0800e-4 | 1.0805e-4 | +0.04 | 152.2 | 152.20 |
| 52.92 | 5.9199e-5 | 5.9084e-5 | -0.19 |  | 148.19 |
| 57.92 | 3.1800e-5 | 3.1838e-5 | +0.12 | 144.2 | 144.20 |
| 62.92 | 1.6805e-5 | 1.6762e-5 | -0.26 |  | 141.85 |
| 67.92 | 8.7300e-6 | 8.7468e-6 | +0.19 | 139.5 | 139.50 |
| 72.92 | 4.4680e-6 | 4.4779e-6 | +0.22 |  | 139.25 |
| 77.92 | 2.2900e-6 | 2.2941e-6 | +0.18 | 139.0 | 139.00 |
| 82.92 | 1.1707e-6 | 1.1748e-6 | +0.35 |  | 139.00 |
| 87.92 | 6.0100e-7 | 6.0273e-7 | +0.29 | 139.0 | 139.00 |
| 92.92 | 3.0900e-7 | 3.0983e-7 | +0.27 |  | 139.00 |
| 97.92 | 1.5900e-7 | 1.5957e-7 | +0.36 | 139.0 | 139.00 |

Density in kg/m3. Over 22 levels: rms 0.24 %, worst 0.44 %. Temperature residuals are zero at the 11 printed levels, because the nodes are those levels.

**Against flight data.** Density of each entry divided by the reference times f(Ls) of section 7:

| z, km | VL1 | VL2 | MPF | Spirit | Opportunity | Phoenix | Curiosity | InSight |
|---|---|---|---|---|---|---|---|---|
| 10 | 1.03 |  | 0.95 | 1.00 | 0.85 | 1.03 | 0.88 | 0.99 |
| 15 | 1.03 |  | 0.92 | 1.00 | 0.88 | 1.02 | 1.05 | 0.99 |
| 20 | 1.02 |  | 0.91 | 1.00 | 0.96 | 0.99 | 1.06 | 1.02 |
| 30 | 1.12 | 1.02 | 0.94 | 1.13 | 1.09 | 0.91 | 1.02 | 1.10 |
| 40 | 1.17 | 0.94 | 0.94 | 1.34 | 1.16 | 0.78 | 0.99 | 1.17 |
| 50 | 1.08 | 1.00 | 1.03 | 1.59 | 1.25 | 0.74 | 0.99 | 1.19 |
| 60 | 0.95 | 1.01 | 1.16 | 1.84 | 1.28 | 0.70 | 1.15 | 1.32 |
| 70 | 1.10 | 1.03 | 0.94 | 2.07 | 1.54 | 0.69 | 1.20 | 1.72 |
| 80 | 1.09 | 0.88 | 0.73 | 2.21 | 1.59 | 0.85 | 0.85 | 1.91 |
| 90 | 1.12 | 0.81 | 0.43 | 2.32 | 1.10 | 1.02 | 0.60 | 1.88 |
| 100 | 1.06 | 0.98 | 0.39 | 2.69 | 1.34 | 1.14 | 0.56 | 1.69 |
| 110 | 1.16 |  | 0.36 | 2.39 | 2.21 | 1.01 | 0.50 |  |
| 120 |  |  | 0.30 |  | 3.96 | 1.06 | 0.39 |  |

Before the season factor, the geometric-mean density of the entries is 1.01 to 1.10 times the reference from 10 to 45 km, 1.14 to 1.28 from 50 to 80 km and 1.06 to 1.11 from 85 to 110 km. Their mean temperature is 2 to 7 K warmer than the reference from 10 to 65 km and 2 to 10 K colder from 70 to 80 km, with a scatter of 7 to 15 K below 65 km.

## 6. Reference profile, 100 to 400 km

| z, km | T, K | M, g/mol | density, kg/m3 | p, Pa |
|---|---|---|---|---|
| 100 | 139.0 | 43.49 | 1.2115e-7 | 3.220e-3 |
| 105 | 139.0 | 43.44 | 6.2515e-8 | 1.663e-3 |
| 110 | 139.0 | 43.38 | 3.2344e-8 | 8.616e-4 |
| 115 | 149.8 | 43.33 | 1.5959e-8 | 4.586e-4 |
| 120 | 159.5 | 43.28 | 8.3284e-9 | 2.552e-4 |
| 125 | 168.2 | 43.23 | 4.5448e-9 | 1.470e-4 |
| 130 | 176.1 | 43.17 | 2.5718e-9 | 8.721e-5 |
| 135 | 183.2 | 43.10 | 1.4989e-9 | 5.297e-5 |
| 140 | 189.6 | 42.91 | 8.9448e-10 | 3.286e-5 |
| 145 | 195.4 | 42.70 | 5.4571e-10 | 2.076e-5 |
| 150 | 200.6 | 42.44 | 3.3938e-10 | 1.333e-5 |
| 155 | 205.3 | 42.15 | 2.1465e-10 | 8.692e-6 |
| 160 | 209.5 | 41.80 | 1.3782e-10 | 5.743e-6 |
| 165 | 213.3 | 41.40 | 8.9701e-11 | 3.843e-6 |
| 170 | 216.8 | 40.93 | 5.9110e-11 | 2.603e-6 |
| 175 | 219.9 | 40.39 | 3.9402e-11 | 1.784e-6 |
| 180 | 222.7 | 39.77 | 2.6551e-11 | 1.236e-6 |
| 185 | 225.3 | 39.07 | 1.8077e-11 | 8.666e-7 |
| 190 | 227.6 | 38.28 | 1.2431e-11 | 6.144e-7 |
| 195 | 229.7 | 37.40 | 8.6326e-12 | 4.407e-7 |
| 200 | 231.5 | 36.44 | 6.0535e-12 | 3.198e-7 |
| 210 | 234.8 | 34.26 | 3.0657e-12 | 1.747e-7 |
| 220 | 237.5 | 31.82 | 1.6164e-12 | 1.003e-7 |
| 230 | 239.7 | 29.26 | 8.8890e-13 | 6.054e-8 |
| 240 | 241.4 | 26.72 | 5.1064e-13 | 3.837e-8 |
| 250 | 242.9 | 24.34 | 3.0660e-13 | 2.545e-8 |
| 260 | 244.1 | 22.21 | 1.9223e-13 | 1.757e-8 |
| 270 | 245.1 | 20.36 | 1.2552e-13 | 1.257e-8 |
| 280 | 246.0 | 18.78 | 8.5029e-14 | 9.261e-9 |
| 290 | 246.7 | 17.43 | 5.9480e-14 | 6.999e-9 |
| 300 | 247.2 | 16.27 | 4.2765e-14 | 5.404e-9 |
| 310 | 247.7 | 15.25 | 3.1466e-14 | 4.250e-9 |
| 320 | 248.1 | 14.33 | 2.3606e-14 | 3.398e-9 |
| 330 | 248.4 | 13.49 | 1.8003e-14 | 2.757e-9 |
| 340 | 248.7 | 12.70 | 1.3927e-14 | 2.267e-9 |
| 350 | 248.9 | 11.96 | 1.0909e-14 | 1.888e-9 |
| 360 | 249.1 | 11.25 | 8.6414e-15 | 1.591e-9 |
| 370 | 249.2 | 10.57 | 6.9174e-15 | 1.355e-9 |
| 380 | 249.3 | 9.93 | 5.5924e-15 | 1.167e-9 |
| 390 | 249.4 | 9.32 | 4.5647e-15 | 1.015e-9 |
| 400 | 249.5 | 8.75 | 3.7608e-15 | 8.912e-10 |

Temperature and molar mass are linear between nodes, and so is ln(density). This departs from the model by at most 0.8 % and keeps hydrostatic balance to 0.5 % over 10 km. Pressure is density times R* T/M.

**What it represents:** the day side at a solar zenith angle of 60 deg, mean Sun distance, F10.7 = 100 at 1 AU. That is 43 at Mars; the median in the source's data is 44.5 [S20]. Confidence: estimate, tied to official measurements.

**How it was made** (`upper_atmosphere.py`, `reference_profile.py`):

- Density at 100 km is the value of the lower part. It was not adjusted.
- Measured CO2, N2, O and Ar densities at 180 to 275 km come from n = n0 + n1/r^2 + n2 F10.7/r^2 [S20, Table 1], official.
- Exospheric temperature is fixed at 250 K. Stone and others measured 249 +- 11 K near 15 h [S21], official.
- A least-squares fit to the 51 densities gives the other three parameters: Bates shape 0.0218 per km of geopotential altitude above 110 km, homopause at 134 km, atomic oxygen 0.61 % there. Residuals are 13 % rms per species (oxygen 21 %), and 5 % rms, 9 % at worst, in the mass density of the four gases.
- N2, Ar and O2 at the homopause are Curiosity's surface values [S27]. CO (1.2 %) and He (54 ppm) are taken from the Mars-GRAM sample [S3].
- CO is the weakest input. A MAVEN orbit shows CO about as abundant as N2 [S22, Fig. 2]; the model has 0.46 of N2. Equal amounts would add 1.5 % to density at 150 km, 5.5 % at 200 km and 10 % at 250 km.

**Checks that did not enter the fit:**

- Temperature at 165 km is 213 K. Seven sets of Stone's Table 2 at 150 to 180 km average 216 K [S21].
- The mean gradient from 110 to 150 km is 1.5 K/km; MAVEN measured 1.3 to 2.7 K/km [S21].
- MAVEN puts the homopause of CO2, N2 and Ar at about 130 km [S22].
- MAVEN flew to density targets of 2.0-3.5 kg/km3 at 115-135 km and 0.05-0.15 kg/km3 at 140-180 km [S19]. The reference has these densities at 127-132 km and 159-172 km.

**How far one case can be from it** (density divided by the reference):

| Case | 130 km | 150 km | 170 km | 180 km | 195 km | Source |
|---|---|---|---|---|---|---|
| Viking 1 entry, Ls 97, 16 h, solar minimum | 1.02 | 0.58 | 0.60 | 0.56 | 0.47 | [S8] official |
| Viking 2 entry, Ls 118, 10 h, solar minimum | 0.55 | 0.33 | 0.13 |  |  | [S8] official |
| Mars-GRAM 2010 sample, Ls 97, 16.5 h, F10.7 = 68 | 0.41 | 0.30 | 0.24 | 0.22 | 0.20 | [S3] official |
| model, exosphere 139 K (night) | 0.93 | 0.54 | 0.26 | 0.18 | 0.11 | estimate |
| model, exosphere 190 K | 0.96 | 0.75 | 0.54 | 0.46 | 0.37 | estimate |
| model, exosphere 330 K | 1.03 | 1.32 | 1.76 | 2.03 | 2.50 | estimate |

One MAVEN orbit at noon near the equator, Ls 256, was far denser [S22, Fig. 2], figure: its CO2 is 3.5, 4.9, 15, 27 times the reference at 135, 150, 200, 250 km.

- **Season and Sun**, dayside at 182.5 km, evaluated from [S20]: aphelion 0.28, perihelion 1.90 (F10.7 = 100); F10.7 = 70 and 150 at mean distance 0.79 and 1.36. More in `thermosphere_season_solar.csv`.
- **Exospheric temperature** in eight MAVEN deep dips [S21, Table 1], official: 260 K at noon, 220 K at 16 h, 232 K at 18 h, 194 K at 14 h near aphelion, 173 K at 20 h, and 135, 129 and 127 K at night. Their plain mean is 184 K. The Mars Climate Database shows about 165, 191 and 280 K for low, average and high solar activity [S24, Fig. 2], figure.
- **For an orbit average** the 190 K column of `reference_upper_variants.csv` is nearer the truth than this dayside reference.
- **Above 275 km the profile is extrapolated.** Drag on Mars Global Surveyor and Odyssey gives 4e-15 to 22e-15 kg/m3 at 390 km and 3e-15 to 19e-15 at 405 km [S20, Fig. 8a], figure. The reference's 4.5e-15 and 3.4e-15 are at the low end. Mars-GRAM 2024 prints 2.63e-15 at 398 km for solar minimum [S4], official, where the reference has 3.9e-15.

## 7. Season: surface pressure

p(Ls) = P0 + sum over k of [a_k cos(k Ls) + b_k sin(k Ls)], in Pa:

| Fit | Site altitude, m | P0 | a1 | b1 | a2 | b2 | a3 | b3 | a4 | b4 | a5 | b5 | a6 | b6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VL1 year 1 | -3624 | 796.70 | 44.37 | -54.27 | -39.24 | 41.4 | 0.9919 | 3.15 | 2.263 | -3.804 | 1.075 | -0.8265 | 0 | 0 |
| VL1 year 2 | -3624 | 797.12 | 45.3 | -53.27 | -39.32 | 37.79 | -1.016 | 2.885 | 1.951 | -3.555 | 0.6924 | -0.7409 | 0 | 0 |
| VL2 year 1 | -4481 | 870.04 | 53.1 | -65.82 | -42.13 | 42.61 | 1.044 | 1.941 | -0.6747 | -4.71 | 0.4269 | 0.006949 | 0 | 0 |
| InSight | -2613 | 721.50 | 36.99 | -33.99 | -34.57 | 36.77 | -0.6312 | -0.6382 | -0.3281 | -3.655 | 0.1213 | 0.6656 | 0.694 | 0.8195 |

- **InSight** (4.5 N, -2613 m): printed in this form [S24, Fig. 12, p. 30], official.
- **Viking** [S25]: published, official, as sine series in sols with a fundamental of 668.59692 sols; means 7.936 and 7.942 mbar at Viking 1 and 8.663 mbar at Viking 2. The rows above are the same curves rewritten in Ls (`seasonal_pressure.py`), estimate. Against the archived sol means [S26] the published curves have rms 0.58 % and 0.75 % at Viking 1 and 1.25 % at Viking 2.
- **Extremes** [S25], official: Viking 1 8.999 mbar at Ls 260 and 6.813 at Ls 148; Viking 2 9.808 and 7.403 mbar.
- **Spread over 14 to 20 degrees of Ls**, as printed [S2, pp. 2-7, 2-8], official: Viking 1 7.794 +- 0.101 mbar (Ls 83-97), 8.884 +- 0.075 (Ls 254-273), 8.716 +- 0.070 in a dust storm (Ls 287-307); Viking 2 9.886 +- 0.091 (Ls 253-272). That is about 1 %.
- **Gale crater:** mean 8.46 mbar over the record used by [S27], official. I found no published harmonic fit for it.

**Season factor.** Site pressure divided by the reference pressure at the site's altitude, averaged over the three sites. The sites agree with that average within 0.4, 1.4 and 1.6 % rms.

    f(Ls) = 1.0897 + 0.0613 cos Ls - 0.0692 sin Ls - 0.0529 cos 2Ls + 0.0543 sin 2Ls
            + 0.0001 cos 3Ls + 0.0019 sin 3Ls + 0.0005 cos 4Ls - 0.0055 sin 4Ls

f is 1 at Ls 110 and 188 (the reference is a Viking-season atmosphere), 0.935 at least (Ls 150) and 1.221 at most (Ls 259). Multiply pressure and density by f and leave temperature alone. Confidence: estimate, made from official data. The test, with density ratios averaged from 9 to 25 km:

| Entry | Ls | f(Ls) | density over reference | after dividing by f |
|---|---|---|---|---|
| VL1 | 97.0 | 1.047 | 1.084 | 1.035 |
| VL2 | 117.6 | 0.980 | 1.023 | 1.044 |
| MPF | 142.7 | 0.937 | 0.863 | 0.920 |
| Spirit | 327.7 | 1.108 | 1.116 | 1.007 |
| Opportunity | 339.1 | 1.099 | 1.012 | 0.921 |
| Phoenix | 76.7 | 1.112 | 1.108 | 0.996 |
| Curiosity | 150.7 | 0.935 | 0.954 | 1.021 |
| InSight | 295.7 | 1.165 | 1.176 | 1.010 |

Scatter of ln(density/reference) among the entries falls from 0.107 to 0.066 at 15 km, 0.105 to 0.047 at 21 km, 0.111 to 0.062 at 25 km and 0.209 to 0.162 at 39 km. Above about 45 km dust and tides dominate and f helps little.

## 8. Dust, latitude, local time

**Regional storm** (Noachis, 25 to 29 November 1997, Mars Global Surveyor) [S7, Fig. 3-16, p. 3-21], figure, read to about 0.01:

| Altitude, km | 5 | 10 | 20 | 30 | 40 | 50 | 60 | 68.75 |
|---|---|---|---|---|---|---|---|---|
| density after / before | 1.26 | 1.26 | 1.34 | 1.45 | 1.55 | 1.70 | 1.98 | 2.26 |

The text gives +10 C at 30 km, +20 C at 50 km, +25 % in density near the surface and over +125 % at 70 km [S7, p. 3-20], official.

**Global storm** (Pollack's model for the Viking 1 site in winter, afternoon, optical depth 5) over the COSPAR mean [S2, Fig. 2-12, p. 2-8], figure, read to about 5 to 7 %. The text says an order of magnitude or more in the upper atmosphere, official. Use it as a stress case:

| Altitude, km (COSPAR datum) | 5 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 | 110 | 120 | 128 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| storm / mean | 1.4 | 1.3 | 1.3 | 1.5 | 1.8 | 2.3 | 3.4 | 5 | 8.2 | 12 | 18 | 28 | 37 | 45 |

- **Dusty season:** after the season factor, Spirit (Ls 328) has 1.8 to 2.7 times the reference density from 60 to 100 km, InSight (Ls 296) 1.3 to 1.9 times and Opportunity (Ls 339) 1.05 to 1.6 times. The two Vikings, Phoenix and Curiosity lie between 0.55 and 1.2 times there.
- **Latitude and season:** density at 20 km varies by a factor of about 2.5 over 2480 radio-occultation profiles between 75 S and 72 N [S17], official. A single column cannot represent this.
- **Winter, 40 to 60 N:** 165 to 190 K below 20 km [S2, Fig. 2-13], figure.
- **Local time:** Pathfinder came in at 3 h at night and has 0.39 to 0.43 times the reference density from 85 to 100 km. Night-side exospheric temperatures are about 90 to 130 K below the day side [S21].

## 9. Density uncertainty for Monte Carlo runs

| z, km | A: Mars-GRAM 1 sigma | entries, n | B: entries, sd of ln | C: same, after f | D: use with plain reference | E: use with reference x f |
|---|---|---|---|---|---|---|
| 0 | 0.020 |  |  |  | 0.12 | 0.07 |
| 5 | 0.020 |  |  |  | 0.12 | 0.07 |
| 10 | 0.023 | 7 | 0.14 | 0.08 | 0.12 | 0.07 |
| 15 | 0.026 | 7 | 0.11 | 0.07 | 0.12 | 0.07 |
| 20 | 0.031 | 7 | 0.10 | 0.05 | 0.12 | 0.06 |
| 25 | 0.035 | 8 | 0.11 | 0.06 | 0.12 | 0.07 |
| 30 | 0.041 | 8 | 0.14 | 0.08 | 0.14 | 0.09 |
| 35 | 0.047 | 8 | 0.18 | 0.13 | 0.18 | 0.14 |
| 40 | 0.054 | 8 | 0.22 | 0.17 | 0.22 | 0.17 |
| 50 | 0.072 | 8 | 0.26 | 0.22 | 0.26 | 0.22 |
| 60 | 0.096 | 8 | 0.30 | 0.28 | 0.31 | 0.28 |
| 70 | 0.127 | 8 | 0.40 | 0.35 | 0.40 | 0.36 |
| 80 | 0.170 | 8 | 0.49 | 0.42 | 0.49 | 0.43 |
| 90 | 0.226 | 8 | 0.63 | 0.55 | 0.65 | 0.58 |
| 100 | 0.300 | 8 | 0.68 | 0.60 | 0.68 | 0.61 |
| 110 | 0.350 | 6 | 0.84 | 0.76 | 0.84 | 0.76 |
| 120 | 0.400 | 4 | 1.25 | 1.17 | 0.88 | 0.82 |
| 125 | 0.425 | 3 | 0.96 | 0.86 | 0.90 | 0.85 |
| 130 | 0.451 |  |  |  | 0.91 | 0.86 |
| 150 | 0.450 |  |  |  | 0.95 | 0.92 |
| 180 | 0.450 |  |  |  | 1.00 | 1.00 |
| 200 |  |  |  |  | 1.06 | 1.06 |
| 250 |  |  |  |  | 1.20 | 1.20 |

- **A**, official: (high - average)/average in the Mars-GRAM 2010 sample [S3, app. C], the spread about its own local mean. It stays at 0.45 above 130 km.
- **B, C**, computed: standard deviation of ln(density/reference) among the entries [S8-S13], before and after the season factor. With eight profiles each value is itself uncertain by about 25 %; with n = 6 or fewer they only indicate a size.
- **D, E, recommended**, estimate: smooth curves through B and C, never below A. Use D with the plain reference and E with the reference times f(Ls). Below 0 km keep the value at 0 km. Above 125 km they are my allowance for season, solar activity and day and night together (section 6).
- **COSPAR envelopes**, "low-cool" and "high-warm" [S2, Fig. 2-4], figure: -3 to +18 % at 0 km, -12 to +27 % at 20 km, -22 to +43 % at 40 km, -35 to +66 % at 60 km, -57 to +136 % at 100 km. Temperature stays within 10 K of the mean below 100 km.

**How to sample.** The logarithm is the natural variable: density = reference x f(Ls) x exp(sum of two parts). Scale pressure by the same factor, so that temperature and the speed of sound stay put.

1. A long part: one unit-normal number per flight, times sqrt(E^2 - A^2) at each altitude. The entry residuals correlate by 0.96, 0.91, 0.78, 0.67 and 0.62 over 5, 10, 20, 30 and 50 km (25 to 100 km, eight entries, `density_dispersion.py`), an e-folding length of about 90 km.
2. A short part with standard deviation A and Mars-GRAM's published correlation [S5, app. B, p. B-12], official: p'(next) = a p' + sqrt(1 - a^2) R, with R a unit-normal number times sigma, a = exp{-[(dx/Lh)^2 + (dy/Lh)^2 + (dz/Lz)^2]^(1/2)}, Lz = 8 km, Lh = 30 + 0.01875 z^2 km up to 600 km.

**What flights and orbiters report**, official:

| Statement | Source |
|---|---|
| Scatter about the mean at one latitude and season: about 2.5 %, range 1 to 4 % (thermal spectrometer, surface to 40 km) | [S17] |
| Observed over Mars-GRAM, matched in place and time, 1 sigma: 6 % (radio occultation), 8.9 % at 2 h and 7.1 % at 14 h (thermal spectrometer) | [S17] |
| Spirit 15 % below prediction at 21 km and Opportunity 17 % at 18 km, about 1 sigma each; Phoenix about 1.5 sigma low. With Pathfinder, all landed 13 to 27 km long | [S16] |
| Mars 2020: up to 150 % denser than predicted aloft, within 12 % below 40 km | [S15] |
| Aerobraking, orbit to orbit: 30 to 40 % (1 sigma); standing waves change density by nearly a factor of two from trough to peak | [S18] |
| MAVEN periapsis: 0.01 to 1.00 kg/km3 observed for a target of 0.05 to 0.15; 1.0 to 11.0 for a target of 2.0 to 3.5 | [S19] |

## 10. Winds

**Design profile: InSight's preflight set.** 8000 dispersed profiles for 4.5 N, Ls 296, early afternoon [S14, Fig. 7], figure (east +-1 m/s, north +-0.5 m/s, worse where the dashed line breaks). It is the only Mars set I found with a stated bound at every altitude. Winds in m/s, toward east and north:

| z, km | east, -3 sigma | mean | +3 sigma | north, -3 sigma | mean | +3 sigma | vertical, 3 sigma |
|---|---|---|---|---|---|---|---|
| 0 | -24 | -2 | 21 | -28 | -3 | 21 | 12.1 |
| 2 | -38 | -6 | 22 | -21 | -3 | 15 | 10.0 |
| 6 | -49 | -11 | 26 | -26 | 0 | 25 | 6.0 |
| 10 | -53 | -14 | 23 | -15 | 11 | 36 | 3.6 |
| 14 | -58 | -18 | 27 | -12 | 7 | 26 | 1.5 |
| 20 | -58 | -11 | 31 | -26 | -6 | 14 | 1.9 |
| 26 | -64 | -16 | 31 | -18 | -1 | 16 | 1.15 |
| 30 | -92 | -27 | 33 | -18 | 1 | 19 | 1.4 |
| 34 | -121 | -49 | 23 | -18 | 6 | 30 | 1.75 |
| 40 | -172 | -76 | 24 | -16 | 14 | 44 | 2.1 |
| 44 | -204 | -82 | 40 | -25 | 14 | 55 | 2.35 |
| 48 and up | -187 | -78 | 30 | -28 | 13 | 55 | 2.25 |

- The bounds are 3 sigma (99.87 % one-sided if normal). The source holds its values constant above 48 km, so they are a bound there, not data.
- Winds and density are uncorrelated in that set [S14, p. 11], official.
- It is one site in one season. For northern winter use the jet below instead.

**Winter jet:** 120 m/s from the west at 25 km near 45 N, and 140 m/s above 30 km near 60 N, inferred from Mariner 9 temperatures by the thermal-wind relation [S2, Fig. 2-13], figure. More than 100 m/s near polar cap edges is inferred but not directly measured [S7, p. 3-19], official.

**Surface:**

- Viking 2, 47.7 N, sensor 1.6 m above ground, about 1000 sols, by season [S2, Tables 2-3 and 2-4, p. 2-9], official, all in `winds_viking2_surface_percentiles.csv`. Strongest 99.9 % values: 20.0 m/s from the west, 17.4 from the east, 17.6 from the north, 15.0 from the south, all at Ls 329 to 360. From Ls 29 to 149 every 0.1 % and 99.9 % value is below 7 m/s.
- Viking landers: about 2 m/s at night and 6 to 8 m/s by day. Models give 20 to 30 m/s on slopes [S7, p. 3-10]; night downslope winds could reach 30 to 40 m/s [S7, p. 3-16], official.
- Over 25 m/s was measured in the one local dust storm seen at a lander, and rarely otherwise [S2, Table 2-5 notes, PDF p. 38], official. NSSDCA lists 2-7 m/s in summer, 5-10 in fall and 17-30 in a dust storm [S34], official.

**Turbulence:** I found no published Mars gust spectrum or design gust. NASA's natural-environments design specification marks "Mars Atmosphere and Surface Phase" as Reserved [S41, section 3.10]. Earth's Dryden or von Karman parameters would be an assumption on Mars and should be labelled so.

## 11. NASA Glenn's classroom equations

h in m, T in C, p in kPa [S35, S36], official but educational. Below 7000 m: T = -31 - 0.000998 h. Above: T = -23.4 - 0.00222 h. Both: p = 0.699 exp(-0.00009 h) and density = p/(0.1921 (T + 273.1)). They are curve fits to Mars Global Surveyor data, made with a school in 1999; no datum is stated. I took h as altitude above the areoid.

| z, km | T Glenn, K | T reference, K | density Glenn, kg/m3 | density reference | ratio | ratio to mean of entries |
|---|---|---|---|---|---|---|
| -8 | 250.1 | 214.0 | 2.989e-2 | 2.669e-2 | 1.12 |  |
| 0 | 242.1 | 213.6 | 1.503e-2 | 1.288e-2 | 1.17 |  |
| 10 | 227.5 | 201.5 | 6.503e-3 | 5.383e-3 | 1.21 | 1.19 |
| 15 | 216.4 | 193.2 | 4.359e-3 | 3.439e-3 | 1.27 | 1.22 |
| 20 | 205.3 | 185.5 | 2.930e-3 | 2.150e-3 | 1.36 | 1.3 |
| 30 | 183.1 | 172.4 | 1.336e-3 | 7.900e-4 | 1.69 | 1.56 |
| 40 | 160.9 | 160.3 | 6.179e-4 | 2.689e-4 | 2.3 | 2.1 |
| 50 | 138.7 | 150.5 | 2.914e-4 | 8.420e-5 | 3.46 | 3.05 |
| 60 | 116.5 | 143.2 | 1.411e-4 | 2.441e-5 | 5.78 | 4.87 |
| 80 | 72.1 | 139.0 | 3.768e-5 | 1.736e-6 | 21.7 | 17.8 |
| 100 | 27.7 | 139.0 | 1.621e-5 | 1.212e-7 | 134 | 121 |

- Up to 15 km they are 12 to 27 % too dense. At 30 km the factor is 1.7, at 50 km 3.5, at 100 km 134.
- The two laws do not balance: a pressure scale height of 11.11 km needs a constant 215.6 K. Their temperature reaches absolute zero at 112.5 km.
- Do not use them for entry or for drag above 20 km.

## 12. Gas properties

**Composition by volume**, Curiosity annual means, **use** [S27], official: CO2 0.951 +- 0.003, N2 0.0259 +- 0.0006, Ar 0.0194 +- 0.0004, O2 1.61e-3 +- 0.09e-3, CO 5.8e-4 +- 0.8e-4. The sum is 0.99849; divide by it. Then **M = 43.487 g/mol, R = 191.194 J/(kg K)**.

Viking [S2], official: CO2 0.955, N2 0.027, Ar 0.016, O2 0.0015, CO 0.0007, so M = 43.484. A change of 1 % in CO2 moves M by 0.11 g/mol. Both sets agree with the reference's 43.49 to 0.02 %.

**Heat capacity.** Rigid rotor plus harmonic vibration of CO2 at 1333, 667 (twice) and 2349 cm-1 [S38], official; as temperatures 1917.9, 959.7 (twice) and 3379.7 K. It reproduces the JANAF table [S37], official, within 0.06 % from 100 to 600 K:

| T, K | cp JANAF, J/(mol K) | cp model | difference, % | cp, J/(kg K) | cp/cv |
|---|---|---|---|---|---|
| 100 | 29.208 | 29.205 | -0.01 | 663.7 | 1.3979 |
| 200 | 32.359 | 32.362 | +0.01 | 735.3 | 1.3458 |
| 298.15 | 37.129 | 37.147 | +0.05 | 843.7 | 1.2886 |
| 300 | 37.221 | 37.232 | +0.03 | 845.7 | 1.2876 |
| 400 | 41.325 | 41.348 | +0.06 | 939.0 | 1.2519 |
| 500 | 44.627 | 44.643 | +0.04 | 1014.0 | 1.2290 |
| 600 | 47.321 | 47.324 | +0.01 | 1075.2 | 1.2132 |
| 1000 | 54.308 | 54.151 | -0.29 | 1234.0 | 1.1808 |
| 1500 | 58.379 | 57.980 | -0.68 | 1326.5 | 1.1661 |
| 2000 | 60.35 | 59.709 | -1.06 | 1371.3 | 1.1598 |

**Viscosity.** Laesecke and Muzny's dilute-gas correlation for CO2 [S39], official: 0.2 % uncertainty from 200 to 700 K, 0.6 % to 100 and 1500 K, 1 % to 2000 K. My transcription matches CoolProp 8.1.0 to five digits at 12 temperatures. Sutherland fits to it, mu = beta T^1.5/(T + S), with Wilke's rule for the mixture and CoolProp 8.1.0 for N2, Ar and O2; CO is taken equal to N2 (`gas_properties.py`), estimate:

| Gas | Range, K | beta, kg/(m s K^0.5) | S, K | worst error, % | rms error, % |
|---|---|---|---|---|---|
| CO2 | 120-300 | 1.3040e-6 | 159.7 | 2.9 | 1.0 |
| CO2 | 120-600 | 1.5290e-6 | 221.1 | 6.7 | 1.7 |
| CO2 | 190-1700 | 1.6613e-6 | 274.0 | 2.9 | 0.4 |
| CO2 | 120-2000 | 1.6479e-6 | 261.2 | 10.0 | 1.4 |
| Mars air | 120-300 | 1.3153e-6 | 158.1 | 2.8 | 1.0 |
| Mars air | 120-600 | 1.5334e-6 | 216.8 | 6.5 | 1.6 |
| Mars air | 190-1700 | 1.6654e-6 | 269.0 | 2.9 | 0.5 |
| Mars air | 120-2000 | 1.6527e-6 | 256.7 | 9.8 | 1.4 |

The set often quoted for CO2 (1.370e-5 Pa s at 273 K, S = 222 K) is within 1 % from 190 to 300 K but 8.5 % low at 120 K and 5.5 % low at 1000 K. I could not read a primary source for it, so it is not recommended.

**Mars air**, Curiosity composition (`mars_air_properties.csv`), estimate:

| T, K | cp, J/(kg K) | cp/cv | speed of sound, m/s | viscosity, Pa s | diameter, m |
|---|---|---|---|---|---|
| 120 | 673.3 | 1.3966 | 179.00 | 6.3977e-6 | 5.490e-10 |
| 140 | 683.6 | 1.3883 | 192.77 | 7.3543e-6 | 5.322e-10 |
| 160 | 698.3 | 1.3770 | 205.24 | 8.3210e-6 | 5.173e-10 |
| 180 | 716.5 | 1.3640 | 216.66 | 9.2970e-6 | 5.040e-10 |
| 200 | 736.9 | 1.3504 | 227.24 | 1.0279e-5 | 4.921e-10 |
| 220 | 758.4 | 1.3371 | 237.15 | 1.1265e-5 | 4.815e-10 |
| 240 | 780.3 | 1.3246 | 246.54 | 1.2249e-5 | 4.719e-10 |
| 260 | 801.9 | 1.3130 | 255.48 | 1.3229e-5 | 4.632e-10 |
| 280 | 823.1 | 1.3026 | 264.07 | 1.4203e-5 | 4.554e-10 |
| 300 | 843.6 | 1.2931 | 272.34 | 1.5168e-5 | 4.484e-10 |
| 400 | 933.8 | 1.2575 | 310.11 | 1.9816e-5 | 4.215e-10 |
| 500 | 1006.2 | 1.2346 | 343.54 | 2.4117e-5 | 4.040e-10 |
| 1000 | 1216.5 | 1.1865 | 476.29 | 4.1431e-5 | 3.666e-10 |
| 1500 | 1301.6 | 1.1722 | 579.80 | 5.4874e-5 | 3.525e-10 |
| 2000 | 1340.2 | 1.1664 | 667.85 | 6.6447e-5 | 3.442e-10 |

The diameter is the hard-sphere value that returns the viscosity, d^2 = (5/16) sqrt(m k T/pi)/mu. Use it for the mean free path at the matching temperature.

## 13. Conflicts between sources

1. **Pressure at the MOLA zero.** Smith and Zuber: 5.2 mbar at Ls 0 [S29]. Three lander barometers, reduced with the reference temperatures: 5.78 mbar at Ls 0 and 5.73 as a mean over Ls. I use the landers, through f(Ls): they agree with each other within 2 %, and the entry densities confirm them.
2. **COSPAR against measurement above 115 km.** At COSPAR 130 and 140 km the table has 170 and 245 K; Viking 1 measured 120 and 166 K [S8]. I use section 6.
3. **Oxygen in the lower thermosphere.** The Mars-GRAM 2010 sample has 6 % at 120 km [S3], the older Stewart model 1 % at its base [S5, S6], and the MAVEN fit 0.6 % at 134 km. I use the fit, since only it rests on measured oxygen.
4. **Molar mass at 80 to 85 km.** The Mars-GRAM sample drops from 43.45 to 41.76 g/mol in 5 km, where oxygen is switched on [S3]. The reference keeps 43.49 up to 100 km.
5. **Gas constant in Mars-GRAM 2024.** Its sample prints R = 188.976 J/(kg K) with M = 43.40 g/mol, for which R*/M is 191.6. Its printed density is therefore 1.4 % above the ideal-gas value [S4]. Use R*/M.
6. **J2.** NSSDCA lists 1960.45e-6 without a reference radius [S34]; GMM-3 gives 1956.61e-6 at 3396.0 km [S31]. A change of radius does not explain 0.2 %. I use GMM-3.
7. **Glenn's upper-zone pressure constant.** The older page has 0.699, the current one 0.669. Only 0.699 is continuous at 7 km, so I take 0.669 for a misprint.
8. **Curiosity's composition.** Early results had CO2 0.949, N2 0.0279, Ar 0.0208 on sols 45 and 77 [S28]. I use the later annual means [S27].
9. **InSight's label** gives a reference radius of 3996.19 km [S13], surely 3396.19. I used the radial distance column, which does not depend on it.

## 14. Not found, and limits

- **Mars Climate Database profiles.** The LMD server did not answer today (connection timed out). Only the design document was readable, from the web archive. It would be the best next step for latitude, season and dust.
- **Mars-GRAM** was not run. Its numbers here are printed sample output.
- **The full COSPAR table** (Seiff 1982, finer steps). I used the abridged table and the departures that Mars-GRAM prints.
- **A tabulated Mars 2020 entry profile,** and any for Tianwen-1. For Mars 2020 I have only the statements of [S15]; I did not search further for Tianwen-1.
- **A public mean density table between 130 and 180 km.** The reference there rests on hydrostatics between two anchored ends.
- **Night-side densities by species.** Only temperatures were found.
- **Mars gust or turbulence design data,** and an official design wind profile (section 10).
- **Measured data below -7.1 km** in Hellas.
- **Coverage:** eight landings between 15 S and 68 N, none in polar winter and none in a global storm. The dispersions cannot cover those cases.

## 15. Files

The CSV tables, scripts and downloads named in this note were working files and are
not in the repository. The nodes the library uses are in
`Cosmos/Rust/cosmos_atmosphere/src/mars.rs`, and their derivation is in
`documents/derivations/MarsAtmosphere.md`.

## 16. Sources

All accessed 2026-12-25.

| Key | Title | Date | Address |
|---|---|---|---|
| S1 | C. G. Justus and R. D. Braun, "Atmospheric Environments for Entry, Descent and Landing (EDL)" | June 2007 | https://ntrs.nasa.gov/citations/20070032693 |
| S2 | D. Kaplan (compiler), "Environment of Mars, 1988", NASA TM 100470 | October 1988 | https://ntrs.nasa.gov/citations/19890004816 |
| S3 | H. L. Justh, "Mars Global Reference Atmospheric Model 2010 Version: Users Guide", NASA/TM-2014-217499 | February 2014 | https://ntrs.nasa.gov/citations/20140003184 |
| S4 | H. L. Justh and others, "Mars-GRAM 2024: User Guide", NASA/TM-20240012934 | October 2024 | https://ntrs.nasa.gov/citations/20240012934 |
| S5 | C. G. Justus, B. F. James, D. L. Johnson, "Mars-GRAM 3.34: Programmer's Guide", NASA TM 108509 | May 1996 | https://ntrs.nasa.gov/citations/19960036976 |
| S6 | C. G. Justus, D. L. Johnson, B. F. James, "A Revised Thermosphere for the Mars Global Reference Atmospheric Model (Mars-GRAM Version 3.4)", NASA TM 108513 | July 1996 | https://ntrs.nasa.gov/citations/19960042695 |
| S7 | M. Alexander (editor), "Mars Transportation Environment Definition Document", NASA/TM-2001-210935 | March 2001 | https://ntrs.nasa.gov/citations/20010046858 |
| S8 | A. Seiff and D. B. Kirk, "Structure of the Atmosphere of Mars in Summer at Mid-Latitudes", J. Geophys. Res. 82(28); data files on the same site | 30 September 1977 | https://atmos.nmsu.edu/data_and_services/atmospheres_data/MARS/viking/logs/Seiff%20JGR%201977.pdf ; https://atmos.nmsu.edu/data_and_services/atmospheres_data/MARS/viking/entry_profiles.html |
| S9 | NASA Planetary Data System (PDS), Pathfinder entry profile, MPFL-M-ASIMET-4-DDR-EDL-V1.0 | archive | https://atmos.nmsu.edu/data_and_services/atmospheres_data/MARS/pathfinder/edl_ddr.zip |
| S10 | PDS, Spirit (MER2) and Opportunity (MER1) entry profiles, MER1/MER2-M-IMU-5-EDL-DERIVED-V1.0 | archive | https://atmos.nmsu.edu/data_and_services/atmospheres_data/MARS/MER/mer.html |
| S11 | PDS, Phoenix entry profile, PHX-M-ASE-5-EDL-RDR-V1.0 | archive | https://atmos.nmsu.edu/data_and_services/atmospheres_data/phoenix/ase.html |
| S12 | C. Holstein-Rathlou, A. Maue, P. Withers, "MSL EDL Atmospheric Reconstruction", PDS | 2015 | https://atmos.nmsu.edu/data_and_services/atmospheres_data/MARS/curiosity/atm_struc.html |
| S13 | PDS, "InSight EDL Atmospheric Reconstruction" | archive | https://atmos.nmsu.edu/data_and_services/atmospheres_data/INSIGHT/insight_edl.html |
| S14 | C. D. Karlgaard and others, "Mars InSight Entry, Descent, and Landing Trajectory and Atmosphere Reconstruction" | file of 16 January 2020 | https://ntrs.nasa.gov/citations/20200003204 |
| S15 | C. D. Karlgaard and others, "Mars Entry, Descent, and Landing Instrumentation 2 Trajectory, Aerodynamics, and Atmosphere Reconstruction" | file of 14 November 2021 | https://ntrs.nasa.gov/citations/20210024320 |
| S16 | P. N. Desai, "All Recent Mars Landers Have Landed Downrange - Are Mars Atmosphere Models Mis-Predicting Density?" | file of 26 August 2008 | https://ntrs.nasa.gov/citations/20080046991 |
| S17 | C. G. Justus, A. L. Duvall, D. L. Johnson, "Mars-GRAM and Database for Mission Design" | file of 14 July 2003 | https://ntrs.nasa.gov/citations/20030062261 |
| S18 | R. H. Tolson and others, "Application of Accelerometer Data to Mars Odyssey Aerobraking and Atmospheric Modeling", AIAA 2002-4533 | August 2002 | https://ntrs.nasa.gov/citations/20030002226 |
| S19 | R. H. Tolson and others, "Atmospheric Modeling Using Accelerometer Data During MAVEN Flight Operations", AAS 17-273 | 2017 | https://ntrs.nasa.gov/citations/20170001621 |
| S20 | X. Fang and others, "The Origins of Long-Term Variability in Martian Upper Atmospheric Densities", JGR Space Physics 127, e2021JA030145 | accepted 7 March 2022 | https://ntrs.nasa.gov/citations/20220005224 ; doi 10.1029/2021JA030145 |
| S21 | S. W. Stone and others, "Thermal Structure of the Martian Upper Atmosphere from MAVEN NGIMS", JGR Planets | 2018 | https://lasp.colorado.edu/maven/files/2018/09/Thermal-Structure-of-the-Martian-Upper-Atmosphere-from-MAVEN-NGIMS.pdf ; doi 10.1029/2018JE005559 |
| S22 | P. R. Mahaffy and others, "Structure and composition of the neutral upper atmosphere of Mars from the MAVEN NGIMS investigation", Geophys. Res. Lett. 42, 8951-8957 | 5 November 2015 | https://pmc.ncbi.nlm.nih.gov/articles/PMC5020595 |
| S23 | C. D. Karlgaard and J. A. Tynis, "Mars Phoenix EDL Trajectory and Atmosphere Reconstruction Using NewSTEP", NASA/TM-2019-220282 | May 2019 | https://ntrs.nasa.gov/citations/20190026499 |
| S24 | F. Forget and others, "Mars Climate Database v6.1 Detailed Design Document" | October 2022 | http://web.archive.org/web/20230531212244id_/http://www-mars.lmd.jussieu.fr/mars/info_web/ddd_MCD_v6.1.pdf |
| S25 | J. E. Tillman and others, "The Martian Annual Atmospheric Pressure Cycle: Years Without Great Dust Storms" (published 1993) | pages of 25 February 2001 | https://atmos.uw.edu/~mars/pressure_annual_cycle/annual_cycle_for_netlander_rev_4/ |
| S26 | PDS, Viking daily average pressure, VL1/VL2-M-MET-4-DAILY-AVG-PRESSURE-V1.0 | archive | https://atmos.nmsu.edu/PDS/data/vl_1001/data/vl_avep.dat |
| S27 | M. G. Trainer and others, "Seasonal Variations in Atmospheric Composition as Measured in Gale Crater, Mars", JGR Planets 124 | accepted 22 October 2019 | https://public.websites.umich.edu/~atreya/Articles/seasonal_variations.pdf ; doi 10.1029/2019JE006175 |
| S28 | H. B. Franz and others, Planetary and Space Science 138, 44-54, Table 5 | 2017 | https://public.websites.umich.edu/~atreya/Articles/Franz_etal_PSS2017InitialSAMCal.pdf ; doi 10.1016/j.pss.2017.01.014 |
| S29 | D. E. Smith and M. T. Zuber, "The relationship between MOLA northern hemisphere topography and the 6.1-mbar atmospheric pressure surface of Mars", Geophys. Res. Lett. 25 (abstract only) | 1998 | https://earthref.org/ERR/18476 ; doi 10.1029/1998GL900085 |
| S30 | PDS, MOLA data set catalog pedrds.cat | archive | https://pds-geosciences.wustl.edu/mgs/mgs-m-mola-5-iegdr-l3-v2/mgsl_2xxx/catalog/pedrds.cat |
| S31 | PDS, GMM-3 gravity field, gmm3_120_sha | release 21 January 2016 | https://pds-geosciences.wustl.edu/mro/mro-m-rss-5-sdp-v1/mrors_1xxx/data/shadr/ |
| S32 | NASA NAIF, planetary constants kernel pck00011.tpc | 27 December 2022 | https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc |
| S33 | NASA NAIF, gm_de440.tpc | from a file of 28 November 2022 | https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/gm_de440.tpc |
| S34 | NASA NSSDCA, "Mars Fact Sheet" | 19 May 2025 | https://nssdc.gsfc.nasa.gov/planetary/factsheet/marsfact.html |
| S35 | NASA Glenn, "Mars Atmosphere Model - Metric Units" (older page) | 13 May 2021 | https://www.grc.nasa.gov/www/k-12/airplane/atmosmrm.html |
| S36 | NASA Glenn, "Mars Atmosphere Equation - Metric" | 2 July 2025 | https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/mars-atmosphere-equation-metric/ |
| S37 | NIST-JANAF table, carbon dioxide gas | no date on page | https://janaf.nist.gov/tables/C-095.html |
| S38 | NIST CCCBDB, carbon dioxide, Release 22 | May 2022 | https://cccbdb.nist.gov/exp2x.asp?casno=124389&charge=0 |
| S39 | A. Laesecke and C. D. Muzny, "Reference Correlation for the Viscosity of Carbon Dioxide", J. Phys. Chem. Ref. Data 46, 013107 | 20 March 2017 | https://pmc.ncbi.nlm.nih.gov/articles/PMC5514612 |
| S40 | NASA GISS, "Mars24 Sunclock - Algorithm and Worked Examples" | 3 April 2025 | https://www.giss.nasa.gov/tools/mars24/help/algorithm.html |
| S41 | NASA, "Cross-Program Design Specification for Natural Environments (DSNE)", SLS-SPEC-159 Revision I | 27 October 2021 | https://ntrs.nasa.gov/citations/20210024522 |
