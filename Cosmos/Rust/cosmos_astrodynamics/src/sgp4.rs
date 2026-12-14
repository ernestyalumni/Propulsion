// Copyright (c) 2023 David RC Dayton
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Vallado SGP4/SDP4 (AIAA 2006-6753), ported from the pious_squid Dart
// transcription of that model. TEME position is kilometers and TEME velocity
// is kilometers per second. The WGS constants stay in kilometers; a caller
// scales if it wants meters.

//! Vallado SGP4/SDP4. States are TEME kilometers and kilometers per second.

use std::f64::consts::PI;

use crate::Vector3;

const TWO_PI: f64 = 2.0 * PI;
const DEG_TO_RAD: f64 = PI / 180.0;
/// Revolutions per day to radians per minute.
const XPDOTP: f64 = 1440.0 / TWO_PI;
const TEMP4: f64 = 1.5e-12;

/// Published Vallado propagator status. Zero is a usable state.
pub const ERROR_NONE: i32 = 0;
/// Mean eccentricity is outside [-0.001, 1).
pub const ERROR_MEAN_ECCENTRICITY: i32 = 1;
/// Mean motion is not positive.
pub const ERROR_MEAN_MOTION: i32 = 2;
/// Perturbed eccentricity is outside [0, 1].
pub const ERROR_PERTURBED_ECCENTRICITY: i32 = 3;
/// Semi-latus rectum is negative.
pub const ERROR_SEMI_LATUS_RECTUM: i32 = 4;
/// Legacy sub-orbital epoch flag. The 2006 initialization no longer raises it;
/// decay is reported as [`ERROR_DECAYED`] from the radius check.
pub const ERROR_SUBORBITAL_EPOCH: i32 = 5;
/// The satellite radius is below one Earth radius.
pub const ERROR_DECAYED: i32 = 6;

/// Which published gravitational-constant set SGP4 uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GravConst {
  /// WGS-72 low-precision constants from Space Track Report 3.
  Wgs72Old,
  /// WGS-72. This is the Vallado default.
  Wgs72,
  /// WGS-84.
  Wgs84,
}

impl Default for GravConst {
  fn default() -> Self {
    GravConst::Wgs72
  }
}

/// AFSPC compatibility mode or the improved mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperationMode {
  /// Vallado operation mode `'a'`. Default.
  Afspc,
  /// Vallado operation mode `'i'`.
  Improved,
}

impl Default for OperationMode {
  fn default() -> Self {
    OperationMode::Afspc
  }
}

impl OperationMode {
  fn code(self) -> u8 {
    match self {
      OperationMode::Afspc => b'a',
      OperationMode::Improved => b'i',
    }
  }
}

/// Earth constants in the units SGP4 actually integrates.
///
/// `mu` is km^3/s^2 and `radius_earth_km` is kilometers. `xke` is Vallado's
/// reciprocal of the canonical minute, `60/sqrt(Re^3/mu)` except for the
/// WGS-72-old set, which stores the published literal.
#[derive(Clone, Copy, Debug)]
pub struct GravConstants {
  pub mu_km3_s2: f64,
  pub radius_earth_km: f64,
  pub xke: f64,
  pub tumin: f64,
  pub j2: f64,
  pub j3: f64,
  pub j4: f64,
  pub j3oj2: f64,
}

/// Constants for `which`. WGS-72 is the default set used by [`Satellite::from_tle`].
pub fn constants_for(which: GravConst) -> GravConstants {
  let (mu, radius, j2, j3, j4, xke_literal): (
    f64,
    f64,
    f64,
    f64,
    f64,
    Option<f64>,
  ) = match which {
    GravConst::Wgs72Old => (
      398600.79964,
      6378.135,
      0.001082616,
      -0.00000253881,
      -0.00000165597,
      Some(0.0743669161),
    ),
    GravConst::Wgs72 => (
      398600.8,
      6378.135,
      0.001082616,
      -0.00000253881,
      -0.00000165597,
      None,
    ),
    GravConst::Wgs84 => (
      398600.5,
      6378.137,
      0.00108262998905,
      -0.00000253215306,
      -0.00000161098761,
      None,
    ),
  };
  let xke = match xke_literal {
    Some(value) => value,
    None => 60.0 / (radius * radius * radius / mu).sqrt(),
  };
  GravConstants {
    mu_km3_s2: mu,
    radius_earth_km: radius,
    xke,
    tumin: 1.0 / xke,
    j2,
    j3,
    j4,
    j3oj2: j3 / j2,
  }
}

/// Already-parsed Kozai mean elements. Angles are radians.
///
/// `epoch_day` is the TLE day of year: January 1 at 00:00 UTC is 1.0.
/// `mean_motion_rev_per_day` is revolutions per day, not radians.
/// `bstar` is the expanded B* (1/Earth radii), not the raw TLE mantissa.
#[derive(Clone, Debug)]
pub struct MeanElements {
  pub satellite_number: Option<String>,
  pub epoch_year: i32,
  pub epoch_day: f64,
  pub bstar: f64,
  pub inclination_rad: f64,
  pub raan_rad: f64,
  pub eccentricity: f64,
  pub argument_of_perigee_rad: f64,
  pub mean_anomaly_rad: f64,
  pub mean_motion_rev_per_day: f64,
  /// Revolutions per day squared. Zero when the TLE derivative is absent.
  pub ndot_rev_per_day2: f64,
  /// Revolutions per day cubed. Zero when the TLE derivative is absent.
  pub nddot_rev_per_day3: f64,
}

impl MeanElements {
  pub fn new(
    epoch_year: i32,
    epoch_day: f64,
    bstar: f64,
    inclination_rad: f64,
    raan_rad: f64,
    eccentricity: f64,
    argument_of_perigee_rad: f64,
    mean_anomaly_rad: f64,
    mean_motion_rev_per_day: f64,
  ) -> Self {
    Self {
      satellite_number: None,
      epoch_year,
      epoch_day,
      bstar,
      inclination_rad,
      raan_rad,
      eccentricity,
      argument_of_perigee_rad,
      mean_anomaly_rad,
      mean_motion_rev_per_day,
      ndot_rev_per_day2: 0.0,
      nddot_rev_per_day3: 0.0,
    }
  }
}

/// TEME state. Kilometers and kilometers per second, plus the Vallado code.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemeState {
  pub position_km: Vector3,
  pub velocity_km_s: Vector3,
  pub error: i32,
}

impl TemeState {
  fn zeros(error: i32) -> Self {
    Self {
      position_km: Vector3::zero(),
      velocity_km_s: Vector3::zero(),
      error,
    }
  }

  pub fn is_ok(self) -> bool {
    self.error == ERROR_NONE
  }
}

/// A requested burn. SGP4 has no thrust state, so every maneuver is rejected.
#[derive(Clone, Copy, Debug)]
pub struct Maneuver {
  pub delta_v_km_s: Vector3,
  pub minutes_from_epoch: f64,
}

/// Message returned by [`Satellite::propagate_with_maneuver`].
pub const MANEUVER_NOT_SUPPORTED: &str = "SGP4 cannot apply a maneuver";

#[allow(dead_code)]
#[derive(Clone, Debug)]
struct SatRec {
  satnum: String,
  classification: String,
  intldesg: String,
  epoch_year: i32,
  epoch_day: f64,
  elnum: i32,
  revnum: i32,
  error: i32,
  operationmode: u8,
  init: u8,
  method: u8,
  isimp: i32,
  aycof: f64,
  con41: f64,
  cc1: f64,
  cc4: f64,
  cc5: f64,
  d2: f64,
  d3: f64,
  d4: f64,
  delmo: f64,
  eta: f64,
  argpdot: f64,
  omgcof: f64,
  sinmao: f64,
  t: f64,
  t2cof: f64,
  t3cof: f64,
  t4cof: f64,
  t5cof: f64,
  x1mth2: f64,
  x7thm1: f64,
  mdot: f64,
  nodedot: f64,
  xlcof: f64,
  xmcof: f64,
  nodecf: f64,
  irez: i32,
  d2201: f64,
  d2211: f64,
  d3210: f64,
  d3222: f64,
  d4410: f64,
  d4422: f64,
  d5220: f64,
  d5232: f64,
  d5421: f64,
  d5433: f64,
  dedt: f64,
  del1: f64,
  del2: f64,
  del3: f64,
  didt: f64,
  dmdt: f64,
  dnodt: f64,
  domdt: f64,
  e3: f64,
  ee2: f64,
  peo: f64,
  pgho: f64,
  pho: f64,
  pinco: f64,
  plo: f64,
  se2: f64,
  se3: f64,
  sgh2: f64,
  sgh3: f64,
  sgh4: f64,
  sh2: f64,
  sh3: f64,
  si2: f64,
  si3: f64,
  sl2: f64,
  sl3: f64,
  sl4: f64,
  gsto: f64,
  xfact: f64,
  xgh2: f64,
  xgh3: f64,
  xgh4: f64,
  xh2: f64,
  xh3: f64,
  xi2: f64,
  xi3: f64,
  xl2: f64,
  xl3: f64,
  xl4: f64,
  xlamo: f64,
  zmol: f64,
  zmos: f64,
  atime: f64,
  xli: f64,
  xni: f64,
  nddot: f64,
  ndot: f64,
  bstar: f64,
  inclo: f64,
  nodeo: f64,
  ecco: f64,
  argpo: f64,
  mo: f64,
  no_kozai: f64,
  no_unkozai: f64,
  tumin: f64,
  mu: f64,
  radius_earth_km: f64,
  xke: f64,
  j2: f64,
  j3: f64,
  j4: f64,
  j3oj2: f64,
  epoch_1950: f64,
}

impl Default for SatRec {
  fn default() -> Self {
    Self {
      satnum: String::new(),
      classification: String::new(),
      intldesg: String::new(),
      epoch_year: 0,
      epoch_day: 0.0,
      elnum: 0,
      revnum: 0,
      error: 0,
      operationmode: b'a',
      init: b'n',
      method: b'n',
      isimp: 0,
      aycof: 0.0,
      con41: 0.0,
      cc1: 0.0,
      cc4: 0.0,
      cc5: 0.0,
      d2: 0.0,
      d3: 0.0,
      d4: 0.0,
      delmo: 0.0,
      eta: 0.0,
      argpdot: 0.0,
      omgcof: 0.0,
      sinmao: 0.0,
      t: 0.0,
      t2cof: 0.0,
      t3cof: 0.0,
      t4cof: 0.0,
      t5cof: 0.0,
      x1mth2: 0.0,
      x7thm1: 0.0,
      mdot: 0.0,
      nodedot: 0.0,
      xlcof: 0.0,
      xmcof: 0.0,
      nodecf: 0.0,
      irez: 0,
      d2201: 0.0,
      d2211: 0.0,
      d3210: 0.0,
      d3222: 0.0,
      d4410: 0.0,
      d4422: 0.0,
      d5220: 0.0,
      d5232: 0.0,
      d5421: 0.0,
      d5433: 0.0,
      dedt: 0.0,
      del1: 0.0,
      del2: 0.0,
      del3: 0.0,
      didt: 0.0,
      dmdt: 0.0,
      dnodt: 0.0,
      domdt: 0.0,
      e3: 0.0,
      ee2: 0.0,
      peo: 0.0,
      pgho: 0.0,
      pho: 0.0,
      pinco: 0.0,
      plo: 0.0,
      se2: 0.0,
      se3: 0.0,
      sgh2: 0.0,
      sgh3: 0.0,
      sgh4: 0.0,
      sh2: 0.0,
      sh3: 0.0,
      si2: 0.0,
      si3: 0.0,
      sl2: 0.0,
      sl3: 0.0,
      sl4: 0.0,
      gsto: 0.0,
      xfact: 0.0,
      xgh2: 0.0,
      xgh3: 0.0,
      xgh4: 0.0,
      xh2: 0.0,
      xh3: 0.0,
      xi2: 0.0,
      xi3: 0.0,
      xl2: 0.0,
      xl3: 0.0,
      xl4: 0.0,
      xlamo: 0.0,
      zmol: 0.0,
      zmos: 0.0,
      atime: 0.0,
      xli: 0.0,
      xni: 0.0,
      nddot: 0.0,
      ndot: 0.0,
      bstar: 0.0,
      inclo: 0.0,
      nodeo: 0.0,
      ecco: 0.0,
      argpo: 0.0,
      mo: 0.0,
      no_kozai: 0.0,
      no_unkozai: 0.0,
      tumin: 0.0,
      mu: 0.0,
      radius_earth_km: 0.0,
      xke: 0.0,
      j2: 0.0,
      j3: 0.0,
      j4: 0.0,
      j3oj2: 0.0,
      epoch_1950: 0.0,
    }
  }
}

/// Initialized SGP4/SDP4 record. Propagation mutates the deep-space integrator.
#[derive(Clone, Debug)]
pub struct Satellite {
  rec: SatRec,
  grav: GravConst,
  mode: OperationMode,
}

impl Satellite {
  /// Parse a two-line element with WGS-72 constants and AFSPC mode `'a'`.
  pub fn from_tle(line1: &str, line2: &str) -> Result<Self, String> {
    Self::from_tle_with(line1, line2, OperationMode::Afspc, GravConst::Wgs72)
  }

  /// Parse a two-line element. `mode` selects AFSPC `'a'` or improved `'i'`.
  pub fn from_tle_with(
    line1: &str,
    line2: &str,
    mode: OperationMode,
    grav: GravConst,
  ) -> Result<Self, String> {
    let parsed = parse_tle(line1, line2)?;
    let mut rec = SatRec::default();
    rec.satnum = parsed.satnum;
    rec.classification = parsed.classification;
    rec.intldesg = parsed.intldesg;
    rec.epoch_year = full_year(parsed.epoch_year);
    rec.epoch_day = parsed.epoch_day;
    rec.elnum = parsed.elnum;
    rec.revnum = parsed.revnum;
    rec.ndot = parsed.ndot / (XPDOTP * 1440.0);
    rec.nddot =
      parsed.nddot * 10.0_f64.powi(parsed.nexp) / (XPDOTP * 1440.0 * 1440.0);
    rec.bstar = parsed.bstar * 10.0_f64.powi(parsed.ibexp);
    rec.inclo = parsed.inclination_deg * DEG_TO_RAD;
    rec.nodeo = parsed.raan_deg * DEG_TO_RAD;
    rec.ecco = parsed.eccentricity;
    rec.argpo = parsed.argument_of_perigee_deg * DEG_TO_RAD;
    rec.mo = parsed.mean_anomaly_deg * DEG_TO_RAD;
    rec.no_kozai = parsed.mean_motion_rev_per_day / XPDOTP;
    rec.epoch_1950 = epoch_days_from_1950(parsed.epoch_year, parsed.epoch_day);
    sgp4init(&mut rec, grav, mode);
    Ok(Self { rec, grav, mode })
  }

  /// Build from mean elements. Defaults are WGS-72 and AFSPC mode `'a'`.
  pub fn from_elements(elements: MeanElements) -> Result<Self, String> {
    Self::from_elements_with(elements, OperationMode::Afspc, GravConst::Wgs72)
  }

  /// Build from mean elements with an explicit mode and constant set.
  pub fn from_elements_with(
    elements: MeanElements,
    mode: OperationMode,
    grav: GravConst,
  ) -> Result<Self, String> {
    require_finite("epoch day", elements.epoch_day)?;
    require_finite("bstar", elements.bstar)?;
    require_finite("inclination", elements.inclination_rad)?;
    require_finite("right ascension", elements.raan_rad)?;
    require_finite("eccentricity", elements.eccentricity)?;
    require_finite("argument of perigee", elements.argument_of_perigee_rad)?;
    require_finite("mean anomaly", elements.mean_anomaly_rad)?;
    require_finite("mean motion", elements.mean_motion_rev_per_day)?;
    require_finite("ndot", elements.ndot_rev_per_day2)?;
    require_finite("nddot", elements.nddot_rev_per_day3)?;
    let mut rec = SatRec::default();
    rec.satnum = elements.satellite_number.unwrap_or_default();
    rec.epoch_year = full_year(elements.epoch_year);
    rec.epoch_day = elements.epoch_day;
    rec.bstar = elements.bstar;
    rec.inclo = elements.inclination_rad;
    rec.nodeo = elements.raan_rad;
    rec.ecco = elements.eccentricity;
    rec.argpo = elements.argument_of_perigee_rad;
    rec.mo = elements.mean_anomaly_rad;
    rec.no_kozai = elements.mean_motion_rev_per_day / XPDOTP;
    rec.ndot = elements.ndot_rev_per_day2 / (XPDOTP * 1440.0);
    rec.nddot = elements.nddot_rev_per_day3 / (XPDOTP * 1440.0 * 1440.0);
    rec.epoch_1950 =
      epoch_days_from_1950(elements.epoch_year, elements.epoch_day);
    sgp4init(&mut rec, grav, mode);
    Ok(Self { rec, grav, mode })
  }

  pub fn grav_const(&self) -> GravConst {
    self.grav
  }

  pub fn operation_mode(&self) -> OperationMode {
    self.mode
  }

  pub fn constants(&self) -> GravConstants {
    constants_for(self.grav)
  }

  pub fn satellite_number(&self) -> &str {
    &self.rec.satnum
  }

  /// Propagate to `minutes_from_epoch` minutes after the element epoch.
  ///
  /// The position is TEME kilometers and the velocity is TEME kilometers per
  /// second. The Vallado error code is returned on the state and is not
  /// dropped. This does not scale the state into meters.
  #[must_use]
  pub fn propagate(&mut self, minutes_from_epoch: f64) -> TemeState {
    sgp4(&mut self.rec, minutes_from_epoch)
  }

  /// Reject a maneuver. SGP4 cannot apply one; the record is left unchanged.
  pub fn propagate_with_maneuver(
    &self,
    _minutes_from_epoch: f64,
    _maneuver: &Maneuver,
  ) -> Result<TemeState, &'static str> {
    Err(MANEUVER_NOT_SUPPORTED)
  }
}

struct ParsedTle {
  satnum: String,
  classification: String,
  intldesg: String,
  epoch_year: i32,
  epoch_day: f64,
  ndot: f64,
  nddot: f64,
  nexp: i32,
  bstar: f64,
  ibexp: i32,
  elnum: i32,
  inclination_deg: f64,
  raan_deg: f64,
  eccentricity: f64,
  argument_of_perigee_deg: f64,
  mean_anomaly_deg: f64,
  mean_motion_rev_per_day: f64,
  revnum: i32,
}

fn require_finite(name: &str, value: f64) -> Result<(), String> {
  if value.is_finite() {
    Ok(())
  } else {
    Err(format!("{name} is not finite"))
  }
}

fn pad_line(line: &str) -> Result<[u8; 130], String> {
  if !line.is_ascii() {
    return Err("TLE line is not ASCII".to_string());
  }
  let mut out = [b' '; 130];
  let bytes = line.as_bytes();
  let n = bytes.len().min(130);
  out[..n].copy_from_slice(&bytes[..n]);
  Ok(out)
}

fn parse_f64_field(text: &str, name: &str) -> Result<f64, String> {
  text
    .trim()
    .parse::<f64>()
    .map_err(|_| format!("TLE {name}"))
}

fn parse_i32_field(text: &str, name: &str) -> Result<i32, String> {
  text
    .trim()
    .parse::<i32>()
    .map_err(|_| format!("TLE {name}"))
}

fn parse_tle(line1_in: &str, line2_in: &str) -> Result<ParsedTle, String> {
  let mut line1 = pad_line(line1_in)?;
  let mut line2 = pad_line(line2_in)?;
  for slot in line1.iter_mut().take(16).skip(10) {
    if *slot == b' ' {
      *slot = b'_';
    }
  }
  if line1[44] != b' ' {
    line1[43] = line1[44];
  }
  line1[44] = b'.';
  if line1[7] == b' ' {
    line1[7] = b'U';
  }
  if line1[9] == b' ' {
    line1[9] = b'.';
  }
  for slot in line1.iter_mut().take(50).skip(45) {
    if *slot == b' ' {
      *slot = b'0';
    }
  }
  if line1[51] == b' ' {
    line1[51] = b'0';
  }
  if line1[53] != b' ' {
    line1[52] = line1[53];
  }
  line1[53] = b'.';
  line2[25] = b'.';
  for slot in line2.iter_mut().take(33).skip(26) {
    if *slot == b' ' {
      *slot = b'0';
    }
  }
  if line1[62] == b' ' {
    line1[62] = b'0';
  }
  if line1[68] == b' ' {
    line1[68] = b'0';
  }
  let line1 =
    std::str::from_utf8(&line1).map_err(|_| "TLE line 1".to_string())?;
  let line2 =
    std::str::from_utf8(&line2).map_err(|_| "TLE line 2".to_string())?;
  let _card1 = parse_i32_field(&line1[0..1], "line number")?;
  let _card2 = parse_i32_field(&line2[0..1], "line number")?;
  let satnum = line2[2..7].trim().to_string();
  let classification = line1[7..8].to_string();
  let intldesg = line1[9..17].replace('_', "").trim().to_string();
  Ok(ParsedTle {
    satnum,
    classification,
    intldesg,
    epoch_year: parse_i32_field(&line1[18..20], "epoch year")?,
    epoch_day: parse_f64_field(&line1[20..32], "epoch day")?,
    ndot: parse_f64_field(&line1[33..43], "ndot")?,
    nddot: parse_f64_field(&line1[43..50], "nddot")?,
    nexp: parse_i32_field(&line1[50..52], "nddot exponent")?,
    bstar: parse_f64_field(&line1[52..59], "bstar")?,
    ibexp: parse_i32_field(&line1[59..61], "bstar exponent")?,
    elnum: parse_i32_field(&line1[64..68], "element number")?,
    inclination_deg: parse_f64_field(&line2[8..16], "inclination")?,
    raan_deg: parse_f64_field(&line2[17..25], "right ascension")?,
    eccentricity: parse_f64_field(&line2[25..33], "eccentricity")?,
    argument_of_perigee_deg: parse_f64_field(
      &line2[34..42],
      "argument of perigee",
    )?,
    mean_anomaly_deg: parse_f64_field(&line2[43..51], "mean anomaly")?,
    mean_motion_rev_per_day: parse_f64_field(&line2[51..63], "mean motion")?,
    revnum: parse_i32_field(&line2[63..68], "revolution number")?,
  })
}

fn full_year(year: i32) -> i32 {
  if year >= 100 {
    year
  } else if year < 57 {
    year + 2000
  } else {
    year + 1900
  }
}

/// Vallado's day-of-year split. Leap years are `year % 4 == 0` only.
fn days_to_mdhms(year: i32, days: f64) -> (i32, i32, i32, i32, f64) {
  let mut length = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  if year % 4 == 0 {
    length[2] = 29;
  }
  let day_of_year = days.floor() as i32;
  let mut i: i32 = 1;
  let mut accumulated = 0;
  while day_of_year > accumulated + length[i as usize] && i < 12 {
    accumulated += length[i as usize];
    i += 1;
  }
  let month = i;
  let day = day_of_year - accumulated;
  let mut temp = (days - day_of_year as f64) * 24.0;
  let hour = temp.floor() as i32;
  temp = (temp - hour as f64) * 60.0;
  let minute = temp.floor() as i32;
  let second = (temp - minute as f64) * 60.0;
  (month, day, hour, minute, second)
}

fn julian_day(
  year: i32,
  month: i32,
  day: i32,
  hour: i32,
  minute: i32,
  second: f64,
) -> (f64, f64) {
  let year_f = year as f64;
  let month_f = month as f64;
  let mut jd = 367.0 * year_f
    - (7.0 * (year_f + ((month_f + 9.0) / 12.0).floor()) * 0.25).floor()
    + (275.0 * month_f / 9.0).floor()
    + day as f64
    + 1721013.5;
  let mut fraction =
    (second + minute as f64 * 60.0 + hour as f64 * 3600.0) / 86400.0;
  if fraction.abs() > 1.0 {
    let whole = fraction.floor();
    jd += whole;
    fraction -= whole;
  }
  (jd, fraction)
}

fn epoch_days_from_1950(year_field: i32, day_of_year: f64) -> f64 {
  let year = full_year(year_field);
  let (month, day, hour, minute, second) = days_to_mdhms(year, day_of_year);
  let (jd, fraction) = julian_day(year, month, day, hour, minute, second);
  jd + fraction - 2433281.5
}

fn gstime(jdut1: f64) -> f64 {
  let tut1 = (jdut1 - 2451545.0) / 36525.0;
  let seconds = -6.2e-6 * tut1 * tut1 * tut1
    + 0.093104 * tut1 * tut1
    + (876600.0 * 3600.0 + 8640184.812866) * tut1
    + 67310.54841;
  let mut gst = (seconds * DEG_TO_RAD / 240.0) % TWO_PI;
  if gst < 0.0 {
    gst += TWO_PI;
  }
  gst
}

fn initl(sat: &mut SatRec) {
  let x2o3 = 2.0 / 3.0;
  let eccsq = sat.ecco * sat.ecco;
  let omeosq = 1.0 - eccsq;
  let rteosq = omeosq.sqrt();
  let cosio = sat.inclo.cos();
  let cosio2 = cosio * cosio;
  let ak = (sat.xke / sat.no_kozai).powf(x2o3);
  let d1 = 0.75 * sat.j2 * (3.0 * cosio2 - 1.0) / (rteosq * omeosq);
  let mut del = d1 / (ak * ak);
  let adel =
    ak * (1.0 - del * del - del * (1.0 / 3.0 + 134.0 * del * del / 81.0));
  del = d1 / (adel * adel);
  sat.no_unkozai = sat.no_kozai / (1.0 + del);
  let con42 = 1.0 - 5.0 * cosio2;
  sat.con41 = -con42 - cosio2 - cosio2;
  sat.method = b'n';
  // AFSPC keeps the 1970 sidereal series. Improved mode uses the IAU series.
  // The Dart source computes the 1970 series and then overwrites it; Vallado
  // selects on the operation mode, and both modes are kept here.
  if sat.operationmode == b'a' {
    let ts70 = sat.epoch_1950 - 7305.0;
    let ds70 = (ts70 + 1.0e-8).floor();
    let tfrac = ts70 - ds70;
    let c1 = 1.72027916940703639e-2;
    let thgr70 = 1.7321343856509374;
    let fk5r = 5.07551419432269442e-15;
    let c1p2p = c1 + TWO_PI;
    sat.gsto =
      (thgr70 + c1 * ds70 + c1p2p * tfrac + ts70 * ts70 * fk5r) % TWO_PI;
    if sat.gsto < 0.0 {
      sat.gsto += TWO_PI;
    }
  } else {
    sat.gsto = gstime(sat.epoch_1950 + 2433281.5);
  }
}

struct InitAux {
  ao: f64,
  cosio: f64,
  cosio2: f64,
  omeosq: f64,
  posq: f64,
  rp: f64,
  rteosq: f64,
  sinio: f64,
  con42: f64,
}

fn init_aux(sat: &SatRec) -> InitAux {
  let x2o3 = 2.0 / 3.0;
  let eccsq = sat.ecco * sat.ecco;
  let omeosq = 1.0 - eccsq;
  let rteosq = omeosq.sqrt();
  let cosio = sat.inclo.cos();
  let cosio2 = cosio * cosio;
  let ao = (sat.xke / sat.no_unkozai).powf(x2o3);
  let po = ao * omeosq;
  InitAux {
    ao,
    cosio,
    cosio2,
    omeosq,
    posq: po * po,
    rp: ao * (1.0 - sat.ecco),
    rteosq,
    sinio: sat.inclo.sin(),
    con42: 1.0 - 5.0 * cosio2,
  }
}

fn sgp4init(sat: &mut SatRec, grav: GravConst, mode: OperationMode) {
  let constants = constants_for(grav);
  sat.operationmode = mode.code();
  sat.init = b'y';
  sat.t = 0.0;
  sat.error = 0;
  sat.method = b'n';
  sat.isimp = 0;
  sat.tumin = constants.tumin;
  sat.mu = constants.mu_km3_s2;
  sat.radius_earth_km = constants.radius_earth_km;
  sat.xke = constants.xke;
  sat.j2 = constants.j2;
  sat.j3 = constants.j3;
  sat.j4 = constants.j4;
  sat.j3oj2 = constants.j3oj2;
  initl(sat);
  let aux = init_aux(sat);
  let ss = 78.0 / sat.radius_earth_km + 1.0;
  let qzms2t_temp = (120.0 - 78.0) / sat.radius_earth_km;
  let qzms2t = qzms2t_temp.powi(4);
  let x2o3 = 2.0 / 3.0;
  if aux.omeosq >= 0.0 || sat.no_unkozai >= 0.0 {
    sat.isimp = 0;
    if aux.rp < (220.0 / sat.radius_earth_km + 1.0) {
      sat.isimp = 1;
    }
    let mut sfour = ss;
    let mut qzms24 = qzms2t;
    let perigee = (aux.rp - 1.0) * sat.radius_earth_km;
    if perigee < 156.0 {
      sfour = perigee - 78.0;
      if perigee < 98.0 {
        sfour = 20.0;
      }
      let qzms24_temp = (120.0 - sfour) / sat.radius_earth_km;
      qzms24 = qzms24_temp.powi(4);
      sfour = sfour / sat.radius_earth_km + 1.0;
    }
    let pinvsq = 1.0 / aux.posq;
    let tsi = 1.0 / (aux.ao - sfour);
    sat.eta = aux.ao * sat.ecco * tsi;
    let etasq = sat.eta * sat.eta;
    let eeta = sat.ecco * sat.eta;
    let psisq = (1.0 - etasq).abs();
    let coef = qzms24 * tsi.powi(4);
    let coef1 = coef / psisq.powf(3.5);
    let cc2 = coef1
      * sat.no_unkozai
      * (aux.ao * (1.0 + 1.5 * etasq + eeta * (4.0 + etasq))
        + 0.375 * sat.j2 * tsi / psisq
          * sat.con41
          * (8.0 + 3.0 * etasq * (8.0 + etasq)));
    sat.cc1 = sat.bstar * cc2;
    let mut cc3 = 0.0;
    if sat.ecco > 1.0e-4 {
      cc3 =
        -2.0 * coef * tsi * sat.j3oj2 * sat.no_unkozai * aux.sinio / sat.ecco;
    }
    sat.x1mth2 = 1.0 - aux.cosio2;
    sat.cc4 = 2.0
      * sat.no_unkozai
      * coef1
      * aux.ao
      * aux.omeosq
      * (sat.eta * (2.0 + 0.5 * etasq) + sat.ecco * (0.5 + 2.0 * etasq)
        - sat.j2 * tsi / (aux.ao * psisq)
          * (-3.0
            * sat.con41
            * (1.0 - 2.0 * eeta + etasq * (1.5 - 0.5 * eeta))
            + 0.75
              * sat.x1mth2
              * (2.0 * etasq - eeta * (1.0 + etasq))
              * (2.0 * sat.argpo).cos()));
    sat.cc5 = 2.0
      * coef1
      * aux.ao
      * aux.omeosq
      * (1.0 + 2.75 * (etasq + eeta) + eeta * etasq);
    let cosio4 = aux.cosio2 * aux.cosio2;
    let temp1 = 1.5 * sat.j2 * pinvsq * sat.no_unkozai;
    let temp2 = 0.5 * temp1 * sat.j2 * pinvsq;
    let temp3 = -0.46875 * sat.j4 * pinvsq * pinvsq * sat.no_unkozai;
    sat.mdot = sat.no_unkozai
      + 0.5 * temp1 * aux.rteosq * sat.con41
      + 0.0625
        * temp2
        * aux.rteosq
        * (13.0 - 78.0 * aux.cosio2 + 137.0 * cosio4);
    sat.argpdot = -0.5 * temp1 * aux.con42
      + 0.0625 * temp2 * (7.0 - 114.0 * aux.cosio2 + 395.0 * cosio4)
      + temp3 * (3.0 - 36.0 * aux.cosio2 + 49.0 * cosio4);
    let xhdot1 = -temp1 * aux.cosio;
    sat.nodedot = xhdot1
      + (0.5 * temp2 * (4.0 - 19.0 * aux.cosio2)
        + 2.0 * temp3 * (3.0 - 7.0 * aux.cosio2))
        * aux.cosio;
    let xpidot = sat.argpdot + sat.nodedot;
    sat.omgcof = sat.bstar * cc3 * sat.argpo.cos();
    sat.xmcof = 0.0;
    if sat.ecco > 1.0e-4 {
      sat.xmcof = -x2o3 * coef * sat.bstar / eeta;
    }
    sat.nodecf = 3.5 * aux.omeosq * xhdot1 * sat.cc1;
    sat.t2cof = 1.5 * sat.cc1;
    if (aux.cosio + 1.0).abs() > 1.5e-12 {
      sat.xlcof = -0.25 * sat.j3oj2 * aux.sinio * (3.0 + 5.0 * aux.cosio)
        / (1.0 + aux.cosio);
    } else {
      sat.xlcof =
        -0.25 * sat.j3oj2 * aux.sinio * (3.0 + 5.0 * aux.cosio) / TEMP4;
    }
    sat.aycof = -0.5 * sat.j3oj2 * aux.sinio;
    let delmotemp = 1.0 + sat.eta * sat.mo.cos();
    sat.delmo = delmotemp * delmotemp * delmotemp;
    sat.sinmao = sat.mo.sin();
    sat.x7thm1 = 7.0 * aux.cosio2 - 1.0;

    if (TWO_PI / sat.no_unkozai) >= 225.0 {
      sat.method = b'd';
      sat.isimp = 1;
      let tc = 0.0;
      let common = dscom(
        sat.epoch_1950,
        sat.ecco,
        sat.argpo,
        tc,
        sat.inclo,
        sat.nodeo,
        sat.no_unkozai,
      );
      sat.e3 = common.e3;
      sat.ee2 = common.ee2;
      sat.peo = common.peo;
      sat.pgho = common.pgho;
      sat.pho = common.pho;
      sat.pinco = common.pinco;
      sat.plo = common.plo;
      sat.se2 = common.se2;
      sat.se3 = common.se3;
      sat.sgh2 = common.sgh2;
      sat.sgh3 = common.sgh3;
      sat.sgh4 = common.sgh4;
      sat.sh2 = common.sh2;
      sat.sh3 = common.sh3;
      sat.si2 = common.si2;
      sat.si3 = common.si3;
      sat.sl2 = common.sl2;
      sat.sl3 = common.sl3;
      sat.sl4 = common.sl4;
      sat.xgh2 = common.xgh2;
      sat.xgh3 = common.xgh3;
      sat.xgh4 = common.xgh4;
      sat.xh2 = common.xh2;
      sat.xh3 = common.xh3;
      sat.xi2 = common.xi2;
      sat.xi3 = common.xi3;
      sat.xl2 = common.xl2;
      sat.xl3 = common.xl3;
      sat.xl4 = common.xl4;
      sat.zmol = common.zmol;
      sat.zmos = common.zmos;
      let mut ep = sat.ecco;
      let mut inclp = sat.inclo;
      let mut nodep = sat.nodeo;
      let mut argpp = sat.argpo;
      let mut mp = sat.mo;
      dpper(
        sat, sat.t, b'y', &mut ep, &mut inclp, &mut nodep, &mut argpp, &mut mp,
      );
      sat.ecco = ep;
      sat.inclo = inclp;
      sat.nodeo = nodep;
      sat.argpo = argpp;
      sat.mo = mp;
      dsinit(sat, &common, tc, xpidot);
    }

    if sat.isimp != 1 {
      let cc1sq = sat.cc1 * sat.cc1;
      sat.d2 = 4.0 * aux.ao * tsi * cc1sq;
      let temp = sat.d2 * tsi * sat.cc1 / 3.0;
      sat.d3 = (17.0 * aux.ao + sfour) * temp;
      sat.d4 =
        0.5 * temp * aux.ao * tsi * (221.0 * aux.ao + 31.0 * sfour) * sat.cc1;
      sat.t3cof = sat.d2 + 2.0 * cc1sq;
      sat.t4cof =
        0.25 * (3.0 * sat.d3 + sat.cc1 * (12.0 * sat.d2 + 10.0 * cc1sq));
      sat.t5cof = 0.2
        * (3.0 * sat.d4
          + 12.0 * sat.cc1 * sat.d3
          + 6.0 * sat.d2 * sat.d2
          + 15.0 * cc1sq * (2.0 * sat.d2 + cc1sq));
    }
  }
  let _epoch_state = sgp4(sat, 0.0);
  sat.init = b'n';
}

struct DeepCommon {
  sinim: f64,
  cosim: f64,
  em: f64,
  emsq: f64,
  e3: f64,
  ee2: f64,
  peo: f64,
  pgho: f64,
  pho: f64,
  pinco: f64,
  plo: f64,
  se2: f64,
  se3: f64,
  sgh2: f64,
  sgh3: f64,
  sgh4: f64,
  sh2: f64,
  sh3: f64,
  si2: f64,
  si3: f64,
  sl2: f64,
  sl3: f64,
  sl4: f64,
  s1: f64,
  s2: f64,
  s3: f64,
  s4: f64,
  s5: f64,
  ss1: f64,
  ss2: f64,
  ss3: f64,
  ss4: f64,
  ss5: f64,
  sz1: f64,
  sz3: f64,
  sz11: f64,
  sz13: f64,
  sz21: f64,
  sz23: f64,
  sz31: f64,
  sz33: f64,
  xgh2: f64,
  xgh3: f64,
  xgh4: f64,
  xh2: f64,
  xh3: f64,
  xi2: f64,
  xi3: f64,
  xl2: f64,
  xl3: f64,
  xl4: f64,
  nm: f64,
  z1: f64,
  z3: f64,
  z11: f64,
  z13: f64,
  z21: f64,
  z23: f64,
  z31: f64,
  z33: f64,
  zmol: f64,
  zmos: f64,
}

fn dscom(
  epoch: f64,
  ep: f64,
  argpp: f64,
  tc: f64,
  inclp: f64,
  nodep: f64,
  np: f64,
) -> DeepCommon {
  let zes = 0.01675;
  let zel = 0.05490;
  let c1ss = 2.9864797e-6;
  let c1l = 4.7968065e-7;
  let zsinis = 0.39785416;
  let zcosis = 0.91744867;
  let zcosgs = 0.1945905;
  let zsings = -0.98088458;
  let nm = np;
  let em = ep;
  let snodm = nodep.sin();
  let cnodm = nodep.cos();
  let sinomm = argpp.sin();
  let cosomm = argpp.cos();
  let sinim = inclp.sin();
  let cosim = inclp.cos();
  let emsq = em * em;
  let betasq = 1.0 - emsq;
  let rtemsq = betasq.sqrt();
  let day = epoch + 18261.5 + tc / 1440.0;
  let xnodce = (4.5236020 - 9.2422029e-4 * day) % TWO_PI;
  let stem = xnodce.sin();
  let ctem = xnodce.cos();
  let zcosil = 0.91375164 - 0.03568096 * ctem;
  let zsinil = (1.0 - zcosil * zcosil).sqrt();
  let zsinhl = 0.089683511 * stem / zsinil;
  let zcoshl = (1.0 - zsinhl * zsinhl).sqrt();
  let gam = 5.8351514 + 0.0019443680 * day;
  let mut zx = 0.39785416 * stem / zsinil;
  let zy = zcoshl * ctem + 0.91744867 * zsinhl * stem;
  zx = zx.atan2(zy);
  zx = gam + zx - xnodce;
  let zcosgl = zx.cos();
  let zsingl = zx.sin();
  let mut zcosg = zcosgs;
  let mut zsing = zsings;
  let mut zcosi = zcosis;
  let mut zsini = zsinis;
  let mut zcosh = cnodm;
  let mut zsinh = snodm;
  let mut cc = c1ss;
  let xnoi = 1.0 / nm;
  let mut s1 = 0.0;
  let mut s2 = 0.0;
  let mut s3 = 0.0;
  let mut s4 = 0.0;
  let mut s5 = 0.0;
  let mut s6 = 0.0;
  let mut s7 = 0.0;
  let mut ss1 = 0.0;
  let mut ss2 = 0.0;
  let mut ss3 = 0.0;
  let mut ss4 = 0.0;
  let mut ss5 = 0.0;
  let mut ss6 = 0.0;
  let mut ss7 = 0.0;
  let mut sz1 = 0.0;
  let mut sz2 = 0.0;
  let mut sz3 = 0.0;
  let mut sz11 = 0.0;
  let mut sz12 = 0.0;
  let mut sz13 = 0.0;
  let mut sz21 = 0.0;
  let mut sz22 = 0.0;
  let mut sz23 = 0.0;
  let mut sz31 = 0.0;
  let mut sz32 = 0.0;
  let mut sz33 = 0.0;
  let mut z1 = 0.0;
  let mut z2 = 0.0;
  let mut z3 = 0.0;
  let mut z11 = 0.0;
  let mut z12 = 0.0;
  let mut z13 = 0.0;
  let mut z21 = 0.0;
  let mut z22 = 0.0;
  let mut z23 = 0.0;
  let mut z31 = 0.0;
  let mut z32 = 0.0;
  let mut z33 = 0.0;
  for lsflg in 1..=2 {
    let a1 = zcosg * zcosh + zsing * zcosi * zsinh;
    let a3 = -zsing * zcosh + zcosg * zcosi * zsinh;
    let a7 = -zcosg * zsinh + zsing * zcosi * zcosh;
    let a8 = zsing * zsini;
    let a9 = zsing * zsinh + zcosg * zcosi * zcosh;
    let a10 = zcosg * zsini;
    let a2 = cosim * a7 + sinim * a8;
    let a4 = cosim * a9 + sinim * a10;
    let a5 = -sinim * a7 + cosim * a8;
    let a6 = -sinim * a9 + cosim * a10;
    let x1 = a1 * cosomm + a2 * sinomm;
    let x2 = a3 * cosomm + a4 * sinomm;
    let x3 = -a1 * sinomm + a2 * cosomm;
    let x4 = -a3 * sinomm + a4 * cosomm;
    let x5 = a5 * sinomm;
    let x6 = a6 * sinomm;
    let x7 = a5 * cosomm;
    let x8 = a6 * cosomm;
    z31 = 12.0 * x1 * x1 - 3.0 * x3 * x3;
    z32 = 24.0 * x1 * x2 - 6.0 * x3 * x4;
    z33 = 12.0 * x2 * x2 - 3.0 * x4 * x4;
    z1 = 3.0 * (a1 * a1 + a2 * a2) + z31 * emsq;
    z2 = 6.0 * (a1 * a3 + a2 * a4) + z32 * emsq;
    z3 = 3.0 * (a3 * a3 + a4 * a4) + z33 * emsq;
    z11 = -6.0 * a1 * a5 + emsq * (-24.0 * x1 * x7 - 6.0 * x3 * x5);
    z12 = -6.0 * (a1 * a6 + a3 * a5)
      + emsq * (-24.0 * (x2 * x7 + x1 * x8) - 6.0 * (x3 * x6 + x4 * x5));
    z13 = -6.0 * a3 * a6 + emsq * (-24.0 * x2 * x8 - 6.0 * x4 * x6);
    z21 = 6.0 * a2 * a5 + emsq * (24.0 * x1 * x5 - 6.0 * x3 * x7);
    z22 = 6.0 * (a4 * a5 + a2 * a6)
      + emsq * (24.0 * (x2 * x5 + x1 * x6) - 6.0 * (x4 * x7 + x3 * x8));
    z23 = 6.0 * a4 * a6 + emsq * (24.0 * x2 * x6 - 6.0 * x4 * x8);
    z1 = z1 + z1 + betasq * z31;
    z2 = z2 + z2 + betasq * z32;
    z3 = z3 + z3 + betasq * z33;
    s3 = cc * xnoi;
    s2 = -0.5 * s3 / rtemsq;
    s4 = s3 * rtemsq;
    s1 = -15.0 * em * s4;
    s5 = x1 * x3 + x2 * x4;
    s6 = x2 * x3 + x1 * x4;
    s7 = x2 * x4 - x1 * x3;
    if lsflg == 1 {
      ss1 = s1;
      ss2 = s2;
      ss3 = s3;
      ss4 = s4;
      ss5 = s5;
      ss6 = s6;
      ss7 = s7;
      sz1 = z1;
      sz2 = z2;
      sz3 = z3;
      sz11 = z11;
      sz12 = z12;
      sz13 = z13;
      sz21 = z21;
      sz22 = z22;
      sz23 = z23;
      sz31 = z31;
      sz32 = z32;
      sz33 = z33;
      zcosg = zcosgl;
      zsing = zsingl;
      zcosi = zcosil;
      zsini = zsinil;
      zcosh = zcoshl * cnodm + zsinhl * snodm;
      zsinh = snodm * zcoshl - cnodm * zsinhl;
      cc = c1l;
    }
  }
  let zmol = (4.7199672 + 0.22997150 * day - gam) % TWO_PI;
  let zmos = (6.2565837 + 0.017201977 * day) % TWO_PI;
  let se2 = 2.0 * ss1 * ss6;
  let se3 = 2.0 * ss1 * ss7;
  let si2 = 2.0 * ss2 * sz12;
  let si3 = 2.0 * ss2 * (sz13 - sz11);
  let sl2 = -2.0 * ss3 * sz2;
  let sl3 = -2.0 * ss3 * (sz3 - sz1);
  let sl4 = -2.0 * ss3 * (-21.0 - 9.0 * emsq) * zes;
  let sgh2 = 2.0 * ss4 * sz32;
  let sgh3 = 2.0 * ss4 * (sz33 - sz31);
  let sgh4 = -18.0 * ss4 * zes;
  let sh2 = -2.0 * ss2 * sz22;
  let sh3 = -2.0 * ss2 * (sz23 - sz21);
  let ee2 = 2.0 * s1 * s6;
  let e3 = 2.0 * s1 * s7;
  let xi2 = 2.0 * s2 * z12;
  let xi3 = 2.0 * s2 * (z13 - z11);
  let xl2 = -2.0 * s3 * z2;
  let xl3 = -2.0 * s3 * (z3 - z1);
  let xl4 = -2.0 * s3 * (-21.0 - 9.0 * emsq) * zel;
  let xgh2 = 2.0 * s4 * z32;
  let xgh3 = 2.0 * s4 * (z33 - z31);
  let xgh4 = -18.0 * s4 * zel;
  let xh2 = -2.0 * s2 * z22;
  let xh3 = -2.0 * s2 * (z23 - z21);
  DeepCommon {
    sinim,
    cosim,
    em,
    emsq,
    e3,
    ee2,
    peo: 0.0,
    pgho: 0.0,
    pho: 0.0,
    pinco: 0.0,
    plo: 0.0,
    se2,
    se3,
    sgh2,
    sgh3,
    sgh4,
    sh2,
    sh3,
    si2,
    si3,
    sl2,
    sl3,
    sl4,
    s1,
    s2,
    s3,
    s4,
    s5,
    ss1,
    ss2,
    ss3,
    ss4,
    ss5,
    sz1,
    sz3,
    sz11,
    sz13,
    sz21,
    sz23,
    sz31,
    sz33,
    xgh2,
    xgh3,
    xgh4,
    xh2,
    xh3,
    xi2,
    xi3,
    xl2,
    xl3,
    xl4,
    nm,
    z1,
    z3,
    z11,
    z13,
    z21,
    z23,
    z31,
    z33,
    zmol,
    zmos,
  }
}

fn dsinit(sat: &mut SatRec, common: &DeepCommon, tc: f64, xpidot: f64) {
  let q22 = 1.7891679e-6;
  let q31 = 2.1460748e-6;
  let q33 = 2.2123015e-7;
  let root22 = 1.7891679e-6;
  let root44 = 7.3636953e-9;
  let root54 = 2.1765803e-9;
  let rptim = 4.37526908801129966e-3;
  let root32 = 3.7393792e-7;
  let root52 = 1.1428639e-7;
  let x2o3 = 2.0 / 3.0;
  let znl = 1.5835218e-4;
  let zns = 1.19459e-5;
  let cosim = common.cosim;
  let sinim = common.sinim;
  let mut em = common.em;
  let mut emsq = common.emsq;
  let mut nm = common.nm;
  sat.irez = 0;
  if nm < 0.0052359877 && nm > 0.0034906585 {
    sat.irez = 1;
  }
  if (8.26e-3..=9.24e-3).contains(&nm) && em >= 0.5 {
    sat.irez = 2;
  }
  let ses = common.ss1 * zns * common.ss5;
  let sis = common.ss2 * zns * (common.sz11 + common.sz13);
  let sls = -zns * common.ss3 * (common.sz1 + common.sz3 - 14.0 - 6.0 * emsq);
  let sghs = common.ss4 * zns * (common.sz31 + common.sz33 - 6.0);
  let mut shs = -zns * common.ss2 * (common.sz21 + common.sz23);
  if sat.inclo < 5.2359877e-2 || sat.inclo > PI - 5.2359877e-2 {
    shs = 0.0;
  }
  if sinim != 0.0 {
    shs /= sinim;
  }
  let sgs = sghs - cosim * shs;
  sat.dedt = ses + common.s1 * znl * common.s5;
  sat.didt = sis + common.s2 * znl * (common.z11 + common.z13);
  sat.dmdt =
    sls - znl * common.s3 * (common.z1 + common.z3 - 14.0 - 6.0 * emsq);
  let sghl = common.s4 * znl * (common.z31 + common.z33 - 6.0);
  let mut shll = -znl * common.s2 * (common.z21 + common.z23);
  if sat.inclo < 5.2359877e-2 || sat.inclo > PI - 5.2359877e-2 {
    shll = 0.0;
  }
  sat.domdt = sgs + sghl;
  sat.dnodt = shs;
  if sinim != 0.0 {
    sat.domdt -= cosim / sinim * shll;
    sat.dnodt += shll / sinim;
  }
  let theta = (sat.gsto + tc * rptim) % TWO_PI;
  if sat.irez != 0 {
    let aonv = (nm / sat.xke).powf(x2o3);
    if sat.irez == 2 {
      let cosisq = cosim * cosim;
      let emo = em;
      em = sat.ecco;
      let emsqo = emsq;
      emsq = sat.ecco * sat.ecco;
      let eoc = em * emsq;
      let g201 = -0.306 - (em - 0.64) * 0.440;
      let (g211, g310, g322, g410, g422, g520) = if em <= 0.65 {
        (
          3.616 - 13.2470 * em + 16.2900 * emsq,
          -19.302 + 117.3900 * em - 228.4190 * emsq + 156.5910 * eoc,
          -18.9068 + 109.7927 * em - 214.6334 * emsq + 146.5816 * eoc,
          -41.122 + 242.6940 * em - 471.0940 * emsq + 313.9530 * eoc,
          -146.407 + 841.8800 * em - 1629.014 * emsq + 1083.4350 * eoc,
          -532.114 + 3017.977 * em - 5740.032 * emsq + 3708.2760 * eoc,
        )
      } else {
        let g520 = if em > 0.715 {
          -5149.66 + 29936.92 * em - 54087.36 * emsq + 31324.56 * eoc
        } else {
          1464.74 - 4664.75 * em + 3763.64 * emsq
        };
        (
          -72.099 + 331.819 * em - 508.738 * emsq + 266.724 * eoc,
          -346.844 + 1582.851 * em - 2415.925 * emsq + 1246.113 * eoc,
          -342.585 + 1554.908 * em - 2366.899 * emsq + 1215.972 * eoc,
          -1052.797 + 4758.686 * em - 7193.992 * emsq + 3651.957 * eoc,
          -3581.690 + 16178.110 * em - 24462.770 * emsq + 12422.520 * eoc,
          g520,
        )
      };
      let (g533, g521, g532) = if em < 0.7 {
        (
          -919.22770 + 4988.6100 * em - 9064.7700 * emsq + 5542.21 * eoc,
          -822.71072 + 4568.6173 * em - 8491.4146 * emsq + 5337.524 * eoc,
          -853.66600 + 4690.2500 * em - 8624.7700 * emsq + 5341.4 * eoc,
        )
      } else {
        (
          -37995.780 + 161616.52 * em - 229838.20 * emsq + 109377.94 * eoc,
          -51752.104 + 218913.95 * em - 309468.16 * emsq + 146349.42 * eoc,
          -40023.880 + 170470.89 * em - 242699.48 * emsq + 115605.82 * eoc,
        )
      };
      let sini2 = sinim * sinim;
      let f220 = 0.75 * (1.0 + 2.0 * cosim + cosisq);
      let f221 = 1.5 * sini2;
      let f321 = 1.875 * sinim * (1.0 - 2.0 * cosim - 3.0 * cosisq);
      let f322 = -1.875 * sinim * (1.0 + 2.0 * cosim - 3.0 * cosisq);
      let f441 = 35.0 * sini2 * f220;
      let f442 = 39.3750 * sini2 * sini2;
      let f522 = 9.84375
        * sinim
        * (sini2 * (1.0 - 2.0 * cosim - 5.0 * cosisq)
          + 0.33333333 * (-2.0 + 4.0 * cosim + 6.0 * cosisq));
      let f523 = sinim
        * (4.92187512 * sini2 * (-2.0 - 4.0 * cosim + 10.0 * cosisq)
          + 6.56250012 * (1.0 + 2.0 * cosim - 3.0 * cosisq));
      let f542 = 29.53125
        * sinim
        * (2.0 - 8.0 * cosim + cosisq * (-12.0 + 8.0 * cosim + 10.0 * cosisq));
      let f543 = 29.53125
        * sinim
        * (-2.0 - 8.0 * cosim + cosisq * (12.0 + 8.0 * cosim - 10.0 * cosisq));
      let xno2 = nm * nm;
      let ainv2 = aonv * aonv;
      let mut temp1 = 3.0 * xno2 * ainv2;
      let mut temp = temp1 * root22;
      sat.d2201 = temp * f220 * g201;
      sat.d2211 = temp * f221 * g211;
      temp1 *= aonv;
      temp = temp1 * root32;
      sat.d3210 = temp * f321 * g310;
      sat.d3222 = temp * f322 * g322;
      temp1 *= aonv;
      temp = 2.0 * temp1 * root44;
      sat.d4410 = temp * f441 * g410;
      sat.d4422 = temp * f442 * g422;
      temp1 *= aonv;
      temp = temp1 * root52;
      sat.d5220 = temp * f522 * g520;
      sat.d5232 = temp * f523 * g532;
      temp = 2.0 * temp1 * root54;
      sat.d5421 = temp * f542 * g521;
      sat.d5433 = temp * f543 * g533;
      sat.xlamo = (sat.mo + sat.nodeo + sat.nodeo - theta - theta) % TWO_PI;
      sat.xfact = sat.mdot + sat.dmdt + 2.0 * (sat.nodedot + sat.dnodt - rptim)
        - sat.no_unkozai;
      em = emo;
      emsq = emsqo;
    }
    if sat.irez == 1 {
      let g200 = 1.0 + emsq * (-2.5 + 0.8125 * emsq);
      let g310 = 1.0 + 2.0 * emsq;
      let g300 = 1.0 + emsq * (-6.0 + 6.60937 * emsq);
      let f220 = 0.75 * (1.0 + cosim) * (1.0 + cosim);
      let f311 =
        0.9375 * sinim * sinim * (1.0 + 3.0 * cosim) - 0.75 * (1.0 + cosim);
      let mut f330 = 1.0 + cosim;
      f330 = 1.875 * f330 * f330 * f330;
      sat.del1 = 3.0 * nm * nm * aonv * aonv;
      sat.del2 = 2.0 * sat.del1 * f220 * g200 * q22;
      sat.del3 = 3.0 * sat.del1 * f330 * g300 * q33 * aonv;
      // del2 and del3 consume the unscaled del1.
      sat.del1 *= f311 * g310 * q31 * aonv;
      sat.xlamo = (sat.mo + sat.nodeo + sat.argpo - theta) % TWO_PI;
      sat.xfact = sat.mdot + xpidot - rptim + sat.dmdt + sat.domdt + sat.dnodt
        - sat.no_unkozai;
    }
    sat.xli = sat.xlamo;
    sat.xni = sat.no_unkozai;
    sat.atime = 0.0;
    nm = sat.no_unkozai;
  }
  let _ = (em, emsq, nm);
}

fn dpper(
  sat: &SatRec,
  t: f64,
  init: u8,
  ep: &mut f64,
  inclp: &mut f64,
  nodep: &mut f64,
  argpp: &mut f64,
  mp: &mut f64,
) {
  let zns = 1.19459e-5;
  let zes = 0.01675;
  let znl = 1.5835218e-4;
  let zel = 0.05490;
  let mut zm = sat.zmos + zns * t;
  if init == b'y' {
    zm = sat.zmos;
  }
  let mut zf = zm + 2.0 * zes * zm.sin();
  let mut sinzf = zf.sin();
  let mut f2 = 0.5 * sinzf * sinzf - 0.25;
  let mut f3 = -0.5 * sinzf * zf.cos();
  let ses = sat.se2 * f2 + sat.se3 * f3;
  let sis = sat.si2 * f2 + sat.si3 * f3;
  let sls = sat.sl2 * f2 + sat.sl3 * f3 + sat.sl4 * sinzf;
  let sghs = sat.sgh2 * f2 + sat.sgh3 * f3 + sat.sgh4 * sinzf;
  let shs = sat.sh2 * f2 + sat.sh3 * f3;
  zm = sat.zmol + znl * t;
  if init == b'y' {
    zm = sat.zmol;
  }
  zf = zm + 2.0 * zel * zm.sin();
  sinzf = zf.sin();
  f2 = 0.5 * sinzf * sinzf - 0.25;
  f3 = -0.5 * sinzf * zf.cos();
  let sel = sat.ee2 * f2 + sat.e3 * f3;
  let sil = sat.xi2 * f2 + sat.xi3 * f3;
  let sll = sat.xl2 * f2 + sat.xl3 * f3 + sat.xl4 * sinzf;
  let sghl = sat.xgh2 * f2 + sat.xgh3 * f3 + sat.xgh4 * sinzf;
  let shll = sat.xh2 * f2 + sat.xh3 * f3;
  let mut pe = ses + sel;
  let mut pinc = sis + sil;
  let mut pl = sls + sll;
  let mut pgh = sghs + sghl;
  let mut ph = shs + shll;
  if init != b'n' {
    return;
  }
  pe -= sat.peo;
  pinc -= sat.pinco;
  pl -= sat.plo;
  pgh -= sat.pgho;
  ph -= sat.pho;
  *inclp += pinc;
  *ep += pe;
  let sinip = inclp.sin();
  let cosip = inclp.cos();
  if *inclp >= 0.2 {
    ph /= sinip;
    pgh -= cosip * ph;
    *argpp += pgh;
    *nodep += ph;
    *mp += pl;
  } else {
    let sinop = nodep.sin();
    let cosop = nodep.cos();
    let mut alfdp = sinip * sinop;
    let mut betdp = sinip * cosop;
    let dalf = ph * cosop + pinc * cosip * sinop;
    let dbet = -ph * sinop + pinc * cosip * cosop;
    alfdp += dalf;
    betdp += dbet;
    *nodep %= TWO_PI;
    if *nodep < 0.0 && sat.operationmode == b'a' {
      *nodep += TWO_PI;
    }
    let mut xls = *mp + *argpp + cosip * *nodep;
    let dls = pl + pgh - pinc * *nodep * sinip;
    xls += dls;
    let xnoh = *nodep;
    *nodep = alfdp.atan2(betdp);
    if *nodep < 0.0 && sat.operationmode == b'a' {
      *nodep += TWO_PI;
    }
    if (xnoh - *nodep).abs() > PI {
      if *nodep < xnoh {
        *nodep += TWO_PI;
      } else {
        *nodep -= TWO_PI;
      }
    }
    *mp += pl;
    *argpp = xls - *mp - cosip * *nodep;
  }
}

fn dspace(
  sat: &mut SatRec,
  t: f64,
  tc: f64,
  em: &mut f64,
  argpm: &mut f64,
  inclm: &mut f64,
  mm: &mut f64,
  nodem: &mut f64,
  nm: &mut f64,
) {
  let fasx2 = 0.13130908;
  let fasx4 = 2.8843198;
  let fasx6 = 0.37448087;
  let g22 = 5.7686396;
  let g32 = 0.95240898;
  let g44 = 1.8014998;
  let g52 = 1.0508330;
  let g54 = 4.4108898;
  let rptim = 4.37526908801129966e-3;
  let stepp = 720.0;
  let stepn = -720.0;
  let step2 = 259200.0;
  let theta = (sat.gsto + tc * rptim) % TWO_PI;
  *em += sat.dedt * t;
  *inclm += sat.didt * t;
  *argpm += sat.domdt * t;
  *nodem += sat.dnodt * t;
  *mm += sat.dmdt * t;
  if sat.irez == 0 {
    return;
  }
  if sat.atime == 0.0 || t * sat.atime <= 0.0 || t.abs() < sat.atime.abs() {
    sat.atime = 0.0;
    sat.xni = sat.no_unkozai;
    sat.xli = sat.xlamo;
  }
  let delt = if t > 0.0 { stepp } else { stepn };
  let mut ft = 0.0;
  let mut xldot = 0.0;
  let mut xndt = 0.0;
  let mut xnddt = 0.0;
  let mut iretn = 381;
  while iretn == 381 {
    if sat.irez != 2 {
      xndt = sat.del1 * (sat.xli - fasx2).sin()
        + sat.del2 * (2.0 * (sat.xli - fasx4)).sin()
        + sat.del3 * (3.0 * (sat.xli - fasx6)).sin();
      xldot = sat.xni + sat.xfact;
      xnddt = sat.del1 * (sat.xli - fasx2).cos()
        + 2.0 * sat.del2 * (2.0 * (sat.xli - fasx4)).cos()
        + 3.0 * sat.del3 * (3.0 * (sat.xli - fasx6)).cos();
      xnddt *= xldot;
    } else {
      let xomi = sat.argpo + sat.argpdot * sat.atime;
      let x2omi = xomi + xomi;
      let x2li = sat.xli + sat.xli;
      xndt = sat.d2201 * (x2omi + sat.xli - g22).sin()
        + sat.d2211 * (sat.xli - g22).sin()
        + sat.d3210 * (xomi + sat.xli - g32).sin()
        + sat.d3222 * (-xomi + sat.xli - g32).sin()
        + sat.d4410 * (x2omi + x2li - g44).sin()
        + sat.d4422 * (x2li - g44).sin()
        + sat.d5220 * (xomi + sat.xli - g52).sin()
        + sat.d5232 * (-xomi + sat.xli - g52).sin()
        + sat.d5421 * (xomi + x2li - g54).sin()
        + sat.d5433 * (-xomi + x2li - g54).sin();
      xldot = sat.xni + sat.xfact;
      xnddt = sat.d2201 * (x2omi + sat.xli - g22).cos()
        + sat.d2211 * (sat.xli - g22).cos()
        + sat.d3210 * (xomi + sat.xli - g32).cos()
        + sat.d3222 * (-xomi + sat.xli - g32).cos()
        + sat.d5220 * (xomi + sat.xli - g52).cos()
        + sat.d5232 * (-xomi + sat.xli - g52).cos()
        + 2.0
          * (sat.d4410 * (x2omi + x2li - g44).cos()
            + sat.d4422 * (x2li - g44).cos()
            + sat.d5421 * (xomi + x2li - g54).cos()
            + sat.d5433 * (-xomi + x2li - g54).cos());
      xnddt *= xldot;
    }
    if (t - sat.atime).abs() >= stepp {
      iretn = 381;
    } else {
      ft = t - sat.atime;
      iretn = 0;
    }
    if iretn == 381 {
      sat.xli += xldot * delt + xndt * step2;
      sat.xni += xndt * delt + xnddt * step2;
      sat.atime += delt;
    }
  }
  *nm = sat.xni + xndt * ft + xnddt * ft * ft * 0.5;
  let xl = sat.xli + xldot * ft + xndt * ft * ft * 0.5;
  if sat.irez != 1 {
    *mm = xl - 2.0 * *nodem + 2.0 * theta;
  } else {
    *mm = xl - *nodem - *argpm + theta;
  }
  *nm = sat.no_unkozai + (*nm - sat.no_unkozai);
}

fn sgp4(sat: &mut SatRec, tsince: f64) -> TemeState {
  let x2o3 = 2.0 / 3.0;
  let vkmpersec = sat.radius_earth_km * sat.xke / 60.0;
  sat.t = tsince;
  sat.error = ERROR_NONE;
  let xmdf = sat.mo + sat.mdot * sat.t;
  let argpdf = sat.argpo + sat.argpdot * sat.t;
  let nodedf = sat.nodeo + sat.nodedot * sat.t;
  let mut argpm = argpdf;
  let mut mm = xmdf;
  let t2 = sat.t * sat.t;
  let mut nodem = nodedf + sat.nodecf * t2;
  let mut tempa = 1.0 - sat.cc1 * sat.t;
  let mut tempe = sat.bstar * sat.cc4 * sat.t;
  let mut templ = sat.t2cof * t2;
  if sat.isimp != 1 {
    let delomg = sat.omgcof * sat.t;
    let delmtemp = 1.0 + sat.eta * xmdf.cos();
    let delm = sat.xmcof * (delmtemp * delmtemp * delmtemp - sat.delmo);
    let temp = delomg + delm;
    mm = xmdf + temp;
    argpm = argpdf - temp;
    let t3 = t2 * sat.t;
    let t4 = t3 * sat.t;
    tempa = tempa - sat.d2 * t2 - sat.d3 * t3 - sat.d4 * t4;
    tempe += sat.bstar * sat.cc5 * (mm.sin() - sat.sinmao);
    templ += sat.t3cof * t3 + t4 * (sat.t4cof + sat.t * sat.t5cof);
  }
  let mut nm = sat.no_unkozai;
  let mut em = sat.ecco;
  let mut inclm = sat.inclo;
  if sat.method == b'd' {
    dspace(
      sat, sat.t, sat.t, &mut em, &mut argpm, &mut inclm, &mut mm, &mut nodem,
      &mut nm,
    );
  }
  if nm <= 0.0 {
    sat.error = ERROR_MEAN_MOTION;
    return TemeState::zeros(sat.error);
  }
  let am = (sat.xke / nm).powf(x2o3) * tempa * tempa;
  nm = sat.xke / am.powf(1.5);
  em -= tempe;
  if em >= 1.0 || em < -0.001 {
    sat.error = ERROR_MEAN_ECCENTRICITY;
    return TemeState::zeros(sat.error);
  }
  if em < 1.0e-6 {
    em = 1.0e-6;
  }
  mm += sat.no_unkozai * templ;
  let mut xlm = mm + argpm + nodem;
  nodem %= TWO_PI;
  argpm %= TWO_PI;
  xlm %= TWO_PI;
  mm = (xlm - argpm - nodem) % TWO_PI;
  let sinim = inclm.sin();
  let cosim = inclm.cos();
  let mut ep = em;
  let mut xincp = inclm;
  let mut argpp = argpm;
  let mut nodep = nodem;
  let mut mp = mm;
  if sat.method == b'd' {
    dpper(
      sat, sat.t, b'n', &mut ep, &mut xincp, &mut nodep, &mut argpp, &mut mp,
    );
    if xincp < 0.0 {
      xincp = -xincp;
      nodep += PI;
      argpp -= PI;
    }
    if ep < 0.0 || ep > 1.0 {
      sat.error = ERROR_PERTURBED_ECCENTRICITY;
      return TemeState::zeros(sat.error);
    }
  }
  let (mut sinip, mut cosip) = (sinim, cosim);
  if sat.method == b'd' {
    sinip = xincp.sin();
    cosip = xincp.cos();
    sat.aycof = -0.5 * sat.j3oj2 * sinip;
    if (cosip + 1.0).abs() > 1.5e-12 {
      sat.xlcof =
        -0.25 * sat.j3oj2 * sinip * (3.0 + 5.0 * cosip) / (1.0 + cosip);
    } else {
      sat.xlcof = -0.25 * sat.j3oj2 * sinip * (3.0 + 5.0 * cosip) / TEMP4;
    }
  }
  let axnl = ep * argpp.cos();
  let temp = 1.0 / (am * (1.0 - ep * ep));
  let aynl = ep * argpp.sin() + temp * sat.aycof;
  let xl = mp + argpp + nodep + temp * sat.xlcof * axnl;
  let u = (xl - nodep) % TWO_PI;
  let mut eo1 = u;
  let mut tem5: f64 = 9999.9;
  let mut ktr = 1;
  let mut sineo1 = 0.0;
  let mut coseo1 = 0.0;
  while tem5.abs() >= 1.0e-12 && ktr <= 10 {
    sineo1 = eo1.sin();
    coseo1 = eo1.cos();
    tem5 = 1.0 - coseo1 * axnl - sineo1 * aynl;
    tem5 = (u - aynl * coseo1 + axnl * sineo1 - eo1) / tem5;
    if tem5.abs() >= 0.95 {
      tem5 = if tem5 > 0.0 { 0.95 } else { -0.95 };
    }
    eo1 += tem5;
    ktr += 1;
  }
  let ecose = axnl * coseo1 + aynl * sineo1;
  let esine = axnl * sineo1 - aynl * coseo1;
  let el2 = axnl * axnl + aynl * aynl;
  let pl = am * (1.0 - el2);
  if pl < 0.0 {
    sat.error = ERROR_SEMI_LATUS_RECTUM;
    return TemeState::zeros(sat.error);
  }
  let rl = am * (1.0 - ecose);
  let rdotl = am.sqrt() * esine / rl;
  let rvdotl = pl.sqrt() / rl;
  let betal = (1.0 - el2).sqrt();
  let temp = esine / (1.0 + betal);
  let sinu = am / rl * (sineo1 - aynl - axnl * temp);
  let cosu = am / rl * (coseo1 - axnl + aynl * temp);
  let mut su = sinu.atan2(cosu);
  let sin2u = (cosu + cosu) * sinu;
  let cos2u = 1.0 - 2.0 * sinu * sinu;
  let temp = 1.0 / pl;
  let temp1 = 0.5 * sat.j2 * temp;
  let temp2 = temp1 * temp;
  if sat.method == b'd' {
    let cosisq = cosip * cosip;
    sat.con41 = 3.0 * cosisq - 1.0;
    sat.x1mth2 = 1.0 - cosisq;
    sat.x7thm1 = 7.0 * cosisq - 1.0;
  }
  let mrt = rl * (1.0 - 1.5 * temp2 * betal * sat.con41)
    + 0.5 * temp1 * sat.x1mth2 * cos2u;
  su -= 0.25 * temp2 * sat.x7thm1 * sin2u;
  let xnode = nodep + 1.5 * temp2 * cosip * sin2u;
  let xinc = xincp + 1.5 * temp2 * cosip * sinip * cos2u;
  let mvt = rdotl - nm * temp1 * sat.x1mth2 * sin2u / sat.xke;
  let rvdot =
    rvdotl + nm * temp1 * (sat.x1mth2 * cos2u + 1.5 * sat.con41) / sat.xke;
  let sinsu = su.sin();
  let cossu = su.cos();
  let snod = xnode.sin();
  let cnod = xnode.cos();
  let sini = xinc.sin();
  let cosi = xinc.cos();
  let xmx = -snod * cosi;
  let xmy = cnod * cosi;
  let ux = xmx * sinsu + cnod * cossu;
  let uy = xmy * sinsu + snod * cossu;
  let uz = sini * sinsu;
  let vx = xmx * cossu - cnod * sinsu;
  let vy = xmy * cossu - snod * sinsu;
  let vz = sini * cossu;
  let state = TemeState {
    position_km: Vector3::new(
      mrt * ux * sat.radius_earth_km,
      mrt * uy * sat.radius_earth_km,
      mrt * uz * sat.radius_earth_km,
    ),
    velocity_km_s: Vector3::new(
      (mvt * ux + rvdot * vx) * vkmpersec,
      (mvt * uy + rvdot * vy) * vkmpersec,
      (mvt * uz + rvdot * vz) * vkmpersec,
    ),
    error: ERROR_NONE,
  };
  if mrt < 1.0 {
    sat.error = ERROR_DECAYED;
    return TemeState {
      error: ERROR_DECAYED,
      ..state
    };
  }
  state
}

#[cfg(test)]
mod tests {
  use super::*;

  // pious_squid test/propagator_test.dart, satellite 00005 (Vanguard 1).
  // The Dart case propagates 21600 seconds, which is 360 minutes.
  const LINE1: &str =
    "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753";
  const LINE2: &str =
    "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667";
  const EXPECTED_X_KM: f64 = -7154.03120202;
  const EXPECTED_Y_KM: f64 = -3783.17682504;
  const EXPECTED_Z_KM: f64 = -3536.19412294;
  const EXPECTED_VX: f64 = 4.741887409;
  const EXPECTED_VY: f64 = -4.151817765;
  const EXPECTED_VZ: f64 = -2.093935425;

  fn position_miss(state: TemeState) -> f64 {
    let dx = state.position_km.x - EXPECTED_X_KM;
    let dy = state.position_km.y - EXPECTED_Y_KM;
    let dz = state.position_km.z - EXPECTED_Z_KM;
    (dx * dx + dy * dy + dz * dz).sqrt()
  }

  #[test]
  fn wgs_constants_match_vallado() {
    let wgs72 = constants_for(GravConst::Wgs72);
    assert!((wgs72.mu_km3_s2 - 398600.8).abs() < 1e-9);
    assert!((wgs72.radius_earth_km - 6378.135).abs() < 1e-12);
    assert!((wgs72.j2 - 1.082616e-3).abs() < 1e-15);
    assert!((wgs72.j3 - -2.53881e-6).abs() < 1e-18);
    assert!((wgs72.j4 - -1.65597e-6).abs() < 1e-18);
    let xke = 60.0 / (wgs72.radius_earth_km.powi(3) / wgs72.mu_km3_s2).sqrt();
    assert!((wgs72.xke - xke).abs() < 1e-12);
    assert!((wgs72.j3oj2 - wgs72.j3 / wgs72.j2).abs() < 1e-15);

    let old = constants_for(GravConst::Wgs72Old);
    assert!((old.mu_km3_s2 - 398600.79964).abs() < 1e-9);
    assert!((old.xke - 0.0743669161).abs() < 1e-16);
    assert!((old.j2 - 0.001082616).abs() < 1e-15);

    let wgs84 = constants_for(GravConst::Wgs84);
    assert!((wgs84.mu_km3_s2 - 398600.5).abs() < 1e-9);
    assert!((wgs84.radius_earth_km - 6378.137).abs() < 1e-12);
    assert!((wgs84.j2 - 0.00108262998905).abs() < 1e-17);
    assert!((wgs84.j3 - -0.00000253215306).abs() < 1e-17);
    assert!((wgs84.j4 - -0.00000161098761).abs() < 1e-17);
    let xke84 = 60.0 / (wgs84.radius_earth_km.powi(3) / wgs84.mu_km3_s2).sqrt();
    assert!((wgs84.xke - xke84).abs() < 1e-12);
  }

  #[test]
  fn vanguard_at_360_minutes_matches_pious_squid() {
    let mut sat = Satellite::from_tle(LINE1, LINE2).expect("tle");
    assert_eq!(sat.grav_const(), GravConst::Wgs72);
    assert_eq!(sat.operation_mode(), OperationMode::Afspc);
    assert_eq!(sat.satellite_number(), "00005");
    let state = sat.propagate(360.0);
    let miss = position_miss(state);
    assert_eq!(state.error, ERROR_NONE, "Vallado error {}", state.error);
    assert!(
      miss <= 1e-6,
      "position miss {miss} km, got ({}, {}, {})",
      state.position_km.x,
      state.position_km.y,
      state.position_km.z
    );
    assert!((state.velocity_km_s.x - EXPECTED_VX).abs() <= 1e-6);
    assert!((state.velocity_km_s.y - EXPECTED_VY).abs() <= 1e-6);
    assert!((state.velocity_km_s.z - EXPECTED_VZ).abs() <= 1e-6);
  }

  #[test]
  fn parsed_elements_match_the_tle_at_the_same_minute() {
    let mut from_lines = Satellite::from_tle(LINE1, LINE2).unwrap();
    let mut elements = MeanElements::new(
      0,
      179.78495062,
      0.28098e-4,
      34.2682 * DEG_TO_RAD,
      348.7242 * DEG_TO_RAD,
      0.1859667,
      331.7664 * DEG_TO_RAD,
      19.3264 * DEG_TO_RAD,
      10.82419157,
    );
    elements.satellite_number = Some("00005".to_string());
    elements.ndot_rev_per_day2 = 2.3e-7;
    let mut from_elements = Satellite::from_elements(elements).unwrap();
    let a = from_lines.propagate(360.0);
    let b = from_elements.propagate(360.0);
    assert_eq!(a.error, ERROR_NONE);
    assert_eq!(b.error, ERROR_NONE);
    let dx = a.position_km.x - b.position_km.x;
    let dy = a.position_km.y - b.position_km.y;
    let dz = a.position_km.z - b.position_km.z;
    assert!((dx * dx + dy * dy + dz * dz).sqrt() <= 1e-6);
  }

  #[test]
  fn maneuver_is_rejected_and_does_not_change_the_state() {
    let mut sat = Satellite::from_tle(LINE1, LINE2).unwrap();
    let before = sat.propagate(360.0);
    let maneuver = Maneuver {
      delta_v_km_s: Vector3::new(0.1, 0.0, 0.0),
      minutes_from_epoch: 10.0,
    };
    let rejected = sat.propagate_with_maneuver(360.0, &maneuver);
    assert_eq!(rejected, Err(MANEUVER_NOT_SUPPORTED));
    let after = sat.propagate(360.0);
    assert_eq!(after.error, ERROR_NONE);
    assert!((after.position_km.x - before.position_km.x).abs() <= 1e-9);
    assert!((after.velocity_km_s.z - before.velocity_km_s.z).abs() <= 1e-12);
  }

  #[test]
  fn eccentricity_at_or_above_one_returns_code_1() {
    let elements =
      MeanElements::new(2000, 179.78495062, 0.0, 0.5, 1.0, 1.1, 0.2, 0.3, 10.0);
    let mut sat = Satellite::from_elements(elements).unwrap();
    let state = sat.propagate(0.0);
    assert_eq!(state.error, ERROR_MEAN_ECCENTRICITY);
    assert_eq!(state.position_km.x, 0.0);
  }

  #[test]
  fn subsurface_orbit_returns_decay_code() {
    let elements =
      MeanElements::new(2000, 1.0, 0.0, 0.2, 0.3, 0.001, 0.4, 0.5, 20.0);
    let mut sat = Satellite::from_elements(elements).unwrap();
    let state = sat.propagate(0.0);
    assert_eq!(state.error, ERROR_DECAYED);
    let radius = state.position_km.norm();
    assert!(radius > 0.0);
    assert!(radius < sat.constants().radius_earth_km);
  }

  #[test]
  fn deep_space_modes_run_and_can_differ() {
    let elements = MeanElements::new(
      2000,
      1.0,
      0.0,
      63.4 * DEG_TO_RAD,
      0.4,
      0.7,
      0.5,
      0.6,
      2.0,
    );
    let mut afspc = Satellite::from_elements_with(
      elements.clone(),
      OperationMode::Afspc,
      GravConst::Wgs72,
    )
    .unwrap();
    let mut improved = Satellite::from_elements_with(
      elements,
      OperationMode::Improved,
      GravConst::Wgs84,
    )
    .unwrap();
    let a = afspc.propagate(1440.0);
    let b = improved.propagate(1440.0);
    assert_eq!(a.error, ERROR_NONE, "afspc deep space error {}", a.error);
    assert_eq!(b.error, ERROR_NONE, "improved deep space error {}", b.error);
    let radius = a.position_km.norm();
    assert!(radius > afspc.constants().radius_earth_km);
    assert!(radius < 100_000.0);
    let dx = a.position_km.x - b.position_km.x;
    let dy = a.position_km.y - b.position_km.y;
    let dz = a.position_km.z - b.position_km.z;
    assert!((dx * dx + dy * dy + dz * dz).sqrt() > 1e-4);
  }
}
