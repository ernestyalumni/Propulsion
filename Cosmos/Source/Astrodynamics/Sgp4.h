//------------------------------------------------------------------------------
// Copyright (c) 2023 David RC Dayton
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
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
// is kilometers per second. The WGS constants stay in kilometers.
//------------------------------------------------------------------------------
#ifndef ASTRODYNAMICS_SGP4_H
#define ASTRODYNAMICS_SGP4_H

#include "Algebra/Modules/Vectors/Vector3.h"

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace Astrodynamics
{
namespace Sgp4
{

using Vector3 = Algebra::Modules::Vectors::Vector3<double>;

inline constexpr double kTwoPi {2.0 * std::numbers::pi};
inline constexpr double kDegToRad {std::numbers::pi / 180.0};
inline constexpr double kXpdotp {1440.0 / kTwoPi};
inline constexpr double kTemp4 {1.5e-12};

inline constexpr int kErrorNone {0};
inline constexpr int kErrorMeanEccentricity {1};
inline constexpr int kErrorMeanMotion {2};
inline constexpr int kErrorPerturbedEccentricity {3};
inline constexpr int kErrorSemiLatusRectum {4};
/// Legacy sub-orbital epoch flag. The 2006 initialization does not raise it.
inline constexpr int kErrorSuborbitalEpoch {5};
inline constexpr int kErrorDecayed {6};

inline constexpr const char* kManeuverNotSupported {
  "SGP4 cannot apply a maneuver"};

enum class GravConst
{
  Wgs72Old,
  Wgs72,
  Wgs84
};

enum class OperationMode
{
  Afspc,
  Improved
};

/// Kilometers and canonical minutes. xke is 60/sqrt(Re^3/mu) except WGS-72-old.
struct GravConstants
{
  double mu_km3_s2;
  double radius_earth_km;
  double xke;
  double tumin;
  double j2;
  double j3;
  double j4;
  double j3oj2;
};

inline GravConstants constants_for(const GravConst which)
{
  double mu {0.0};
  double radius {0.0};
  double j2 {0.0};
  double j3 {0.0};
  double j4 {0.0};
  std::optional<double> xke_literal {};
  switch (which)
  {
    case GravConst::Wgs72Old:
      mu = 398600.79964;
      radius = 6378.135;
      j2 = 0.001082616;
      j3 = -0.00000253881;
      j4 = -0.00000165597;
      xke_literal = 0.0743669161;
      break;
    case GravConst::Wgs72:
      mu = 398600.8;
      radius = 6378.135;
      j2 = 0.001082616;
      j3 = -0.00000253881;
      j4 = -0.00000165597;
      break;
    case GravConst::Wgs84:
      mu = 398600.5;
      radius = 6378.137;
      j2 = 0.00108262998905;
      j3 = -0.00000253215306;
      j4 = -0.00000161098761;
      break;
  }
  const double xke {
    xke_literal.has_value()
      ? *xke_literal
      : 60.0 / std::sqrt(radius * radius * radius / mu)};
  return GravConstants {mu, radius, xke, 1.0 / xke, j2, j3, j4, j3 / j2};
}

/// Kozai mean elements. Angles are radians. Epoch day is the TLE day of year.
struct MeanElements
{
  std::optional<std::string> satellite_number {};
  int epoch_year {0};
  double epoch_day {0.0};
  double bstar {0.0};
  double inclination_rad {0.0};
  double raan_rad {0.0};
  double eccentricity {0.0};
  double argument_of_perigee_rad {0.0};
  double mean_anomaly_rad {0.0};
  double mean_motion_rev_per_day {0.0};
  double ndot_rev_per_day2 {0.0};
  double nddot_rev_per_day3 {0.0};
};

/// TEME kilometers, kilometers per second, and the Vallado error code.
struct TemeState
{
  Vector3 position_km {};
  Vector3 velocity_km_s {};
  int error {kErrorNone};
};

struct Maneuver
{
  Vector3 delta_v_km_s {};
  double minutes_from_epoch {0.0};
};

namespace detail
{

inline char mode_code(const OperationMode mode)
{
  return mode == OperationMode::Afspc ? 'a' : 'i';
}

inline double pow10_int(const int exponent)
{
  double scale {1.0};
  const int steps {exponent < 0 ? -exponent : exponent};
  for (int i {0}; i < steps; ++i)
  {
    scale *= 10.0;
  }
  return exponent < 0 ? 1.0 / scale : scale;
}

inline double fourth(const double value)
{
  const double square {value * value};
  return square * square;
}

struct Record
{
  std::string satnum {};
  int epoch_year {0};
  double epoch_day {0.0};
  int error {0};
  char operationmode {'a'};
  char init {'n'};
  char method {'n'};
  int isimp {0};
  double aycof {0.0};
  double con41 {0.0};
  double cc1 {0.0};
  double cc4 {0.0};
  double cc5 {0.0};
  double d2 {0.0};
  double d3 {0.0};
  double d4 {0.0};
  double delmo {0.0};
  double eta {0.0};
  double argpdot {0.0};
  double omgcof {0.0};
  double sinmao {0.0};
  double t {0.0};
  double t2cof {0.0};
  double t3cof {0.0};
  double t4cof {0.0};
  double t5cof {0.0};
  double x1mth2 {0.0};
  double x7thm1 {0.0};
  double mdot {0.0};
  double nodedot {0.0};
  double xlcof {0.0};
  double xmcof {0.0};
  double nodecf {0.0};
  int irez {0};
  double d2201 {0.0};
  double d2211 {0.0};
  double d3210 {0.0};
  double d3222 {0.0};
  double d4410 {0.0};
  double d4422 {0.0};
  double d5220 {0.0};
  double d5232 {0.0};
  double d5421 {0.0};
  double d5433 {0.0};
  double dedt {0.0};
  double del1 {0.0};
  double del2 {0.0};
  double del3 {0.0};
  double didt {0.0};
  double dmdt {0.0};
  double dnodt {0.0};
  double domdt {0.0};
  double e3 {0.0};
  double ee2 {0.0};
  double peo {0.0};
  double pgho {0.0};
  double pho {0.0};
  double pinco {0.0};
  double plo {0.0};
  double se2 {0.0};
  double se3 {0.0};
  double sgh2 {0.0};
  double sgh3 {0.0};
  double sgh4 {0.0};
  double sh2 {0.0};
  double sh3 {0.0};
  double si2 {0.0};
  double si3 {0.0};
  double sl2 {0.0};
  double sl3 {0.0};
  double sl4 {0.0};
  double gsto {0.0};
  double xfact {0.0};
  double xgh2 {0.0};
  double xgh3 {0.0};
  double xgh4 {0.0};
  double xh2 {0.0};
  double xh3 {0.0};
  double xi2 {0.0};
  double xi3 {0.0};
  double xl2 {0.0};
  double xl3 {0.0};
  double xl4 {0.0};
  double xlamo {0.0};
  double zmol {0.0};
  double zmos {0.0};
  double atime {0.0};
  double xli {0.0};
  double xni {0.0};
  double nddot {0.0};
  double ndot {0.0};
  double bstar {0.0};
  double inclo {0.0};
  double nodeo {0.0};
  double ecco {0.0};
  double argpo {0.0};
  double mo {0.0};
  double no_kozai {0.0};
  double no_unkozai {0.0};
  double tumin {0.0};
  double mu {0.0};
  double radius_earth_km {0.0};
  double xke {0.0};
  double j2 {0.0};
  double j3 {0.0};
  double j4 {0.0};
  double j3oj2 {0.0};
  double epoch_1950 {0.0};
};

struct DeepCommon
{
  double sinim {0.0};
  double cosim {0.0};
  double em {0.0};
  double emsq {0.0};
  double e3 {0.0};
  double ee2 {0.0};
  double peo {0.0};
  double pgho {0.0};
  double pho {0.0};
  double pinco {0.0};
  double plo {0.0};
  double se2 {0.0};
  double se3 {0.0};
  double sgh2 {0.0};
  double sgh3 {0.0};
  double sgh4 {0.0};
  double sh2 {0.0};
  double sh3 {0.0};
  double si2 {0.0};
  double si3 {0.0};
  double sl2 {0.0};
  double sl3 {0.0};
  double sl4 {0.0};
  double s1 {0.0};
  double s2 {0.0};
  double s3 {0.0};
  double s4 {0.0};
  double s5 {0.0};
  double ss1 {0.0};
  double ss2 {0.0};
  double ss3 {0.0};
  double ss4 {0.0};
  double ss5 {0.0};
  double sz1 {0.0};
  double sz3 {0.0};
  double sz11 {0.0};
  double sz13 {0.0};
  double sz21 {0.0};
  double sz23 {0.0};
  double sz31 {0.0};
  double sz33 {0.0};
  double xgh2 {0.0};
  double xgh3 {0.0};
  double xgh4 {0.0};
  double xh2 {0.0};
  double xh3 {0.0};
  double xi2 {0.0};
  double xi3 {0.0};
  double xl2 {0.0};
  double xl3 {0.0};
  double xl4 {0.0};
  double nm {0.0};
  double z1 {0.0};
  double z3 {0.0};
  double z11 {0.0};
  double z13 {0.0};
  double z21 {0.0};
  double z23 {0.0};
  double z31 {0.0};
  double z33 {0.0};
  double zmol {0.0};
  double zmos {0.0};
};

inline int full_year(const int year)
{
  if (year >= 100)
  {
    return year;
  }
  return year < 57 ? year + 2000 : year + 1900;
}

inline void days_to_mdhms(
  const int year,
  const double days,
  int& month,
  int& day,
  int& hour,
  int& minute,
  double& second)
{
  int length[13] {0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  if (year % 4 == 0)
  {
    length[2] = 29;
  }
  const int day_of_year {static_cast<int>(std::floor(days))};
  int index {1};
  int accumulated {0};
  while (day_of_year > accumulated + length[index] && index < 12)
  {
    accumulated += length[index];
    ++index;
  }
  month = index;
  day = day_of_year - accumulated;
  double temp {(days - static_cast<double>(day_of_year)) * 24.0};
  hour = static_cast<int>(std::floor(temp));
  temp = (temp - static_cast<double>(hour)) * 60.0;
  minute = static_cast<int>(std::floor(temp));
  second = (temp - static_cast<double>(minute)) * 60.0;
}

inline void julian_day(
  const int year,
  const int month,
  const int day,
  const int hour,
  const int minute,
  const double second,
  double& jd,
  double& fraction)
{
  const double year_f {static_cast<double>(year)};
  const double month_f {static_cast<double>(month)};
  jd = 367.0 * year_f
    - std::floor(7.0 * (year_f + std::floor((month_f + 9.0) / 12.0)) * 0.25)
    + std::floor(275.0 * month_f / 9.0)
    + static_cast<double>(day)
    + 1721013.5;
  fraction = (second + static_cast<double>(minute) * 60.0
    + static_cast<double>(hour) * 3600.0) / 86400.0;
  if (std::fabs(fraction) > 1.0)
  {
    const double whole {std::floor(fraction)};
    jd += whole;
    fraction -= whole;
  }
}

inline double epoch_days_from_1950(const int year_field, const double day_of_year)
{
  const int year {full_year(year_field)};
  int month {0};
  int day {0};
  int hour {0};
  int minute {0};
  double second {0.0};
  days_to_mdhms(year, day_of_year, month, day, hour, minute, second);
  double jd {0.0};
  double fraction {0.0};
  julian_day(year, month, day, hour, minute, second, jd, fraction);
  return jd + fraction - 2433281.5;
}

inline double gstime(const double jdut1)
{
  const double tut1 {(jdut1 - 2451545.0) / 36525.0};
  const double seconds {-6.2e-6 * tut1 * tut1 * tut1
    + 0.093104 * tut1 * tut1
    + (876600.0 * 3600.0 + 8640184.812866) * tut1
    + 67310.54841};
  double gst {std::fmod(seconds * kDegToRad / 240.0, kTwoPi)};
  if (gst < 0.0)
  {
    gst += kTwoPi;
  }
  return gst;
}

inline void initl(Record& sat)
{
  const double x2o3 {2.0 / 3.0};
  const double eccsq {sat.ecco * sat.ecco};
  const double omeosq {1.0 - eccsq};
  const double rteosq {std::sqrt(omeosq)};
  const double cosio {std::cos(sat.inclo)};
  const double cosio2 {cosio * cosio};
  const double ak {std::pow(sat.xke / sat.no_kozai, x2o3)};
  const double d1 {0.75 * sat.j2 * (3.0 * cosio2 - 1.0) / (rteosq * omeosq)};
  double del {d1 / (ak * ak)};
  const double adel {
    ak * (1.0 - del * del - del * (1.0 / 3.0 + 134.0 * del * del / 81.0))};
  del = d1 / (adel * adel);
  sat.no_unkozai = sat.no_kozai / (1.0 + del);
  const double con42 {1.0 - 5.0 * cosio2};
  sat.con41 = -con42 - cosio2 - cosio2;
  sat.method = 'n';
  // AFSPC keeps the 1970 sidereal series. Improved mode uses the IAU series.
  if (sat.operationmode == 'a')
  {
    const double ts70 {sat.epoch_1950 - 7305.0};
    const double ds70 {std::floor(ts70 + 1.0e-8)};
    const double tfrac {ts70 - ds70};
    const double c1 {1.72027916940703639e-2};
    const double thgr70 {1.7321343856509374};
    const double fk5r {5.07551419432269442e-15};
    const double c1p2p {c1 + kTwoPi};
    sat.gsto = std::fmod(
      thgr70 + c1 * ds70 + c1p2p * tfrac + ts70 * ts70 * fk5r, kTwoPi);
    if (sat.gsto < 0.0)
    {
      sat.gsto += kTwoPi;
    }
  }
  else
  {
    sat.gsto = gstime(sat.epoch_1950 + 2433281.5);
  }
}

struct InitAux
{
  double ao;
  double cosio;
  double cosio2;
  double omeosq;
  double posq;
  double rp;
  double rteosq;
  double sinio;
  double con42;
};

inline InitAux init_aux(const Record& sat)
{
  const double x2o3 {2.0 / 3.0};
  const double eccsq {sat.ecco * sat.ecco};
  const double omeosq {1.0 - eccsq};
  const double rteosq {std::sqrt(omeosq)};
  const double cosio {std::cos(sat.inclo)};
  const double cosio2 {cosio * cosio};
  const double ao {std::pow(sat.xke / sat.no_unkozai, x2o3)};
  const double po {ao * omeosq};
  return InitAux {
    ao,
    cosio,
    cosio2,
    omeosq,
    po * po,
    ao * (1.0 - sat.ecco),
    rteosq,
    std::sin(sat.inclo),
    1.0 - 5.0 * cosio2};
}

inline void dpper(
  const Record& sat,
  const double t,
  const char init,
  double& ep,
  double& inclp,
  double& nodep,
  double& argpp,
  double& mp);

inline void dsinit(
  Record& sat,
  const DeepCommon& common,
  const double tc,
  const double xpidot);

inline DeepCommon dscom(
  const double epoch,
  const double ep,
  const double argpp,
  const double tc,
  const double inclp,
  const double nodep,
  const double np)
{
  const double zes {0.01675};
  const double zel {0.05490};
  const double c1ss {2.9864797e-6};
  const double c1l {4.7968065e-7};
  const double zsinis {0.39785416};
  const double zcosis {0.91744867};
  const double zcosgs {0.1945905};
  const double zsings {-0.98088458};
  const double nm {np};
  const double em {ep};
  const double snodm {std::sin(nodep)};
  const double cnodm {std::cos(nodep)};
  const double sinomm {std::sin(argpp)};
  const double cosomm {std::cos(argpp)};
  const double sinim {std::sin(inclp)};
  const double cosim {std::cos(inclp)};
  const double emsq {em * em};
  const double betasq {1.0 - emsq};
  const double rtemsq {std::sqrt(betasq)};
  const double day {epoch + 18261.5 + tc / 1440.0};
  const double xnodce {std::fmod(4.5236020 - 9.2422029e-4 * day, kTwoPi)};
  const double stem {std::sin(xnodce)};
  const double ctem {std::cos(xnodce)};
  const double zcosil {0.91375164 - 0.03568096 * ctem};
  const double zsinil {std::sqrt(1.0 - zcosil * zcosil)};
  const double zsinhl {0.089683511 * stem / zsinil};
  const double zcoshl {std::sqrt(1.0 - zsinhl * zsinhl)};
  const double gam {5.8351514 + 0.0019443680 * day};
  double zx {0.39785416 * stem / zsinil};
  const double zy {zcoshl * ctem + 0.91744867 * zsinhl * stem};
  zx = std::atan2(zx, zy);
  zx = gam + zx - xnodce;
  const double zcosgl {std::cos(zx)};
  const double zsingl {std::sin(zx)};
  double zcosg {zcosgs};
  double zsing {zsings};
  double zcosi {zcosis};
  double zsini {zsinis};
  double zcosh {cnodm};
  double zsinh {snodm};
  double cc {c1ss};
  const double xnoi {1.0 / nm};
  double s1 {0.0};
  double s2 {0.0};
  double s3 {0.0};
  double s4 {0.0};
  double s5 {0.0};
  double s6 {0.0};
  double s7 {0.0};
  double ss1 {0.0};
  double ss2 {0.0};
  double ss3 {0.0};
  double ss4 {0.0};
  double ss5 {0.0};
  double ss6 {0.0};
  double ss7 {0.0};
  double sz1 {0.0};
  double sz2 {0.0};
  double sz3 {0.0};
  double sz11 {0.0};
  double sz12 {0.0};
  double sz13 {0.0};
  double sz21 {0.0};
  double sz22 {0.0};
  double sz23 {0.0};
  double sz31 {0.0};
  double sz32 {0.0};
  double sz33 {0.0};
  double z1 {0.0};
  double z2 {0.0};
  double z3 {0.0};
  double z11 {0.0};
  double z12 {0.0};
  double z13 {0.0};
  double z21 {0.0};
  double z22 {0.0};
  double z23 {0.0};
  double z31 {0.0};
  double z32 {0.0};
  double z33 {0.0};
  for (int lsflg {1}; lsflg <= 2; ++lsflg)
  {
    const double a1 {zcosg * zcosh + zsing * zcosi * zsinh};
    const double a3 {-zsing * zcosh + zcosg * zcosi * zsinh};
    const double a7 {-zcosg * zsinh + zsing * zcosi * zcosh};
    const double a8 {zsing * zsini};
    const double a9 {zsing * zsinh + zcosg * zcosi * zcosh};
    const double a10 {zcosg * zsini};
    const double a2 {cosim * a7 + sinim * a8};
    const double a4 {cosim * a9 + sinim * a10};
    const double a5 {-sinim * a7 + cosim * a8};
    const double a6 {-sinim * a9 + cosim * a10};
    const double x1 {a1 * cosomm + a2 * sinomm};
    const double x2 {a3 * cosomm + a4 * sinomm};
    const double x3 {-a1 * sinomm + a2 * cosomm};
    const double x4 {-a3 * sinomm + a4 * cosomm};
    const double x5 {a5 * sinomm};
    const double x6 {a6 * sinomm};
    const double x7 {a5 * cosomm};
    const double x8 {a6 * cosomm};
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
    if (lsflg == 1)
    {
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
  DeepCommon out {};
  out.sinim = sinim;
  out.cosim = cosim;
  out.em = em;
  out.emsq = emsq;
  out.e3 = 2.0 * s1 * s7;
  out.ee2 = 2.0 * s1 * s6;
  out.se2 = 2.0 * ss1 * ss6;
  out.se3 = 2.0 * ss1 * ss7;
  out.si2 = 2.0 * ss2 * sz12;
  out.si3 = 2.0 * ss2 * (sz13 - sz11);
  out.sl2 = -2.0 * ss3 * sz2;
  out.sl3 = -2.0 * ss3 * (sz3 - sz1);
  out.sl4 = -2.0 * ss3 * (-21.0 - 9.0 * emsq) * zes;
  out.sgh2 = 2.0 * ss4 * sz32;
  out.sgh3 = 2.0 * ss4 * (sz33 - sz31);
  out.sgh4 = -18.0 * ss4 * zes;
  out.sh2 = -2.0 * ss2 * sz22;
  out.sh3 = -2.0 * ss2 * (sz23 - sz21);
  out.xi2 = 2.0 * s2 * z12;
  out.xi3 = 2.0 * s2 * (z13 - z11);
  out.xl2 = -2.0 * s3 * z2;
  out.xl3 = -2.0 * s3 * (z3 - z1);
  out.xl4 = -2.0 * s3 * (-21.0 - 9.0 * emsq) * zel;
  out.xgh2 = 2.0 * s4 * z32;
  out.xgh3 = 2.0 * s4 * (z33 - z31);
  out.xgh4 = -18.0 * s4 * zel;
  out.xh2 = -2.0 * s2 * z22;
  out.xh3 = -2.0 * s2 * (z23 - z21);
  out.s1 = s1;
  out.s2 = s2;
  out.s3 = s3;
  out.s4 = s4;
  out.s5 = s5;
  out.ss1 = ss1;
  out.ss2 = ss2;
  out.ss3 = ss3;
  out.ss4 = ss4;
  out.ss5 = ss5;
  out.sz1 = sz1;
  out.sz3 = sz3;
  out.sz11 = sz11;
  out.sz13 = sz13;
  out.sz21 = sz21;
  out.sz23 = sz23;
  out.sz31 = sz31;
  out.sz33 = sz33;
  out.z1 = z1;
  out.z3 = z3;
  out.z11 = z11;
  out.z13 = z13;
  out.z21 = z21;
  out.z23 = z23;
  out.z31 = z31;
  out.z33 = z33;
  out.nm = nm;
  out.zmol = std::fmod(4.7199672 + 0.22997150 * day - gam, kTwoPi);
  out.zmos = std::fmod(6.2565837 + 0.017201977 * day, kTwoPi);
  return out;
}

inline void dpper(
  const Record& sat,
  const double t,
  const char init,
  double& ep,
  double& inclp,
  double& nodep,
  double& argpp,
  double& mp)
{
  const double zns {1.19459e-5};
  const double zes {0.01675};
  const double znl {1.5835218e-4};
  const double zel {0.05490};
  double zm {sat.zmos + zns * t};
  if (init == 'y')
  {
    zm = sat.zmos;
  }
  double zf {zm + 2.0 * zes * std::sin(zm)};
  double sinzf {std::sin(zf)};
  double f2 {0.5 * sinzf * sinzf - 0.25};
  double f3 {-0.5 * sinzf * std::cos(zf)};
  const double ses {sat.se2 * f2 + sat.se3 * f3};
  const double sis {sat.si2 * f2 + sat.si3 * f3};
  const double sls {sat.sl2 * f2 + sat.sl3 * f3 + sat.sl4 * sinzf};
  const double sghs {sat.sgh2 * f2 + sat.sgh3 * f3 + sat.sgh4 * sinzf};
  const double shs {sat.sh2 * f2 + sat.sh3 * f3};
  zm = sat.zmol + znl * t;
  if (init == 'y')
  {
    zm = sat.zmol;
  }
  zf = zm + 2.0 * zel * std::sin(zm);
  sinzf = std::sin(zf);
  f2 = 0.5 * sinzf * sinzf - 0.25;
  f3 = -0.5 * sinzf * std::cos(zf);
  const double sel {sat.ee2 * f2 + sat.e3 * f3};
  const double sil {sat.xi2 * f2 + sat.xi3 * f3};
  const double sll {sat.xl2 * f2 + sat.xl3 * f3 + sat.xl4 * sinzf};
  const double sghl {sat.xgh2 * f2 + sat.xgh3 * f3 + sat.xgh4 * sinzf};
  const double shll {sat.xh2 * f2 + sat.xh3 * f3};
  double pe {ses + sel};
  double pinc {sis + sil};
  double pl {sls + sll};
  double pgh {sghs + sghl};
  double ph {shs + shll};
  if (init != 'n')
  {
    return;
  }
  pe -= sat.peo;
  pinc -= sat.pinco;
  pl -= sat.plo;
  pgh -= sat.pgho;
  ph -= sat.pho;
  inclp += pinc;
  ep += pe;
  const double sinip {std::sin(inclp)};
  const double cosip {std::cos(inclp)};
  if (inclp >= 0.2)
  {
    ph /= sinip;
    pgh -= cosip * ph;
    argpp += pgh;
    nodep += ph;
    mp += pl;
  }
  else
  {
    const double sinop {std::sin(nodep)};
    const double cosop {std::cos(nodep)};
    double alfdp {sinip * sinop};
    double betdp {sinip * cosop};
    const double dalf {ph * cosop + pinc * cosip * sinop};
    const double dbet {-ph * sinop + pinc * cosip * cosop};
    alfdp += dalf;
    betdp += dbet;
    nodep = std::fmod(nodep, kTwoPi);
    if (nodep < 0.0 && sat.operationmode == 'a')
    {
      nodep += kTwoPi;
    }
    double xls {mp + argpp + cosip * nodep};
    const double dls {pl + pgh - pinc * nodep * sinip};
    xls += dls;
    const double xnoh {nodep};
    nodep = std::atan2(alfdp, betdp);
    if (nodep < 0.0 && sat.operationmode == 'a')
    {
      nodep += kTwoPi;
    }
    if (std::fabs(xnoh - nodep) > std::numbers::pi)
    {
      if (nodep < xnoh)
      {
        nodep += kTwoPi;
      }
      else
      {
        nodep -= kTwoPi;
      }
    }
    mp += pl;
    argpp = xls - mp - cosip * nodep;
  }
}

inline void dsinit(
  Record& sat,
  const DeepCommon& common,
  const double tc,
  const double xpidot)
{
  const double q22 {1.7891679e-6};
  const double q31 {2.1460748e-6};
  const double q33 {2.2123015e-7};
  const double root22 {1.7891679e-6};
  const double root44 {7.3636953e-9};
  const double root54 {2.1765803e-9};
  const double rptim {4.37526908801129966e-3};
  const double root32 {3.7393792e-7};
  const double root52 {1.1428639e-7};
  const double x2o3 {2.0 / 3.0};
  const double znl {1.5835218e-4};
  const double zns {1.19459e-5};
  const double cosim {common.cosim};
  const double sinim {common.sinim};
  double em {common.em};
  double emsq {common.emsq};
  const double nm {common.nm};
  sat.irez = 0;
  if (nm < 0.0052359877 && nm > 0.0034906585)
  {
    sat.irez = 1;
  }
  if (nm >= 8.26e-3 && nm <= 9.24e-3 && em >= 0.5)
  {
    sat.irez = 2;
  }
  const double ses {common.ss1 * zns * common.ss5};
  const double sis {common.ss2 * zns * (common.sz11 + common.sz13)};
  const double sls {
    -zns * common.ss3 * (common.sz1 + common.sz3 - 14.0 - 6.0 * emsq)};
  const double sghs {common.ss4 * zns * (common.sz31 + common.sz33 - 6.0)};
  double shs {-zns * common.ss2 * (common.sz21 + common.sz23)};
  if (sat.inclo < 5.2359877e-2 || sat.inclo > std::numbers::pi - 5.2359877e-2)
  {
    shs = 0.0;
  }
  if (sinim != 0.0)
  {
    shs /= sinim;
  }
  const double sgs {sghs - cosim * shs};
  sat.dedt = ses + common.s1 * znl * common.s5;
  sat.didt = sis + common.s2 * znl * (common.z11 + common.z13);
  sat.dmdt = sls - znl * common.s3 * (common.z1 + common.z3 - 14.0 - 6.0 * emsq);
  const double sghl {common.s4 * znl * (common.z31 + common.z33 - 6.0)};
  double shll {-znl * common.s2 * (common.z21 + common.z23)};
  if (sat.inclo < 5.2359877e-2 || sat.inclo > std::numbers::pi - 5.2359877e-2)
  {
    shll = 0.0;
  }
  sat.domdt = sgs + sghl;
  sat.dnodt = shs;
  if (sinim != 0.0)
  {
    sat.domdt -= cosim / sinim * shll;
    sat.dnodt += shll / sinim;
  }
  const double theta {std::fmod(sat.gsto + tc * rptim, kTwoPi)};
  if (sat.irez != 0)
  {
    const double aonv {std::pow(nm / sat.xke, x2o3)};
    if (sat.irez == 2)
    {
      const double cosisq {cosim * cosim};
      const double emo {em};
      em = sat.ecco;
      const double emsqo {emsq};
      emsq = sat.ecco * sat.ecco;
      const double eoc {em * emsq};
      const double g201 {-0.306 - (em - 0.64) * 0.440};
      double g211 {0.0};
      double g310 {0.0};
      double g322 {0.0};
      double g410 {0.0};
      double g422 {0.0};
      double g520 {0.0};
      if (em <= 0.65)
      {
        g211 = 3.616 - 13.2470 * em + 16.2900 * emsq;
        g310 = -19.302 + 117.3900 * em - 228.4190 * emsq + 156.5910 * eoc;
        g322 = -18.9068 + 109.7927 * em - 214.6334 * emsq + 146.5816 * eoc;
        g410 = -41.122 + 242.6940 * em - 471.0940 * emsq + 313.9530 * eoc;
        g422 = -146.407 + 841.8800 * em - 1629.014 * emsq + 1083.4350 * eoc;
        g520 = -532.114 + 3017.977 * em - 5740.032 * emsq + 3708.2760 * eoc;
      }
      else
      {
        g211 = -72.099 + 331.819 * em - 508.738 * emsq + 266.724 * eoc;
        g310 = -346.844 + 1582.851 * em - 2415.925 * emsq + 1246.113 * eoc;
        g322 = -342.585 + 1554.908 * em - 2366.899 * emsq + 1215.972 * eoc;
        g410 = -1052.797 + 4758.686 * em - 7193.992 * emsq + 3651.957 * eoc;
        g422 = -3581.690 + 16178.110 * em - 24462.770 * emsq + 12422.520 * eoc;
        g520 = em > 0.715
          ? -5149.66 + 29936.92 * em - 54087.36 * emsq + 31324.56 * eoc
          : 1464.74 - 4664.75 * em + 3763.64 * emsq;
      }
      double g533 {0.0};
      double g521 {0.0};
      double g532 {0.0};
      if (em < 0.7)
      {
        g533 = -919.22770 + 4988.6100 * em - 9064.7700 * emsq + 5542.21 * eoc;
        g521 = -822.71072 + 4568.6173 * em - 8491.4146 * emsq + 5337.524 * eoc;
        g532 = -853.66600 + 4690.2500 * em - 8624.7700 * emsq + 5341.4 * eoc;
      }
      else
      {
        g533 = -37995.780 + 161616.52 * em - 229838.20 * emsq + 109377.94 * eoc;
        g521 = -51752.104 + 218913.95 * em - 309468.16 * emsq + 146349.42 * eoc;
        g532 = -40023.880 + 170470.89 * em - 242699.48 * emsq + 115605.82 * eoc;
      }
      const double sini2 {sinim * sinim};
      const double f220 {0.75 * (1.0 + 2.0 * cosim + cosisq)};
      const double f221 {1.5 * sini2};
      const double f321 {1.875 * sinim * (1.0 - 2.0 * cosim - 3.0 * cosisq)};
      const double f322 {-1.875 * sinim * (1.0 + 2.0 * cosim - 3.0 * cosisq)};
      const double f441 {35.0 * sini2 * f220};
      const double f442 {39.3750 * sini2 * sini2};
      const double f522 {9.84375 * sinim
        * (sini2 * (1.0 - 2.0 * cosim - 5.0 * cosisq)
          + 0.33333333 * (-2.0 + 4.0 * cosim + 6.0 * cosisq))};
      const double f523 {sinim
        * (4.92187512 * sini2 * (-2.0 - 4.0 * cosim + 10.0 * cosisq)
          + 6.56250012 * (1.0 + 2.0 * cosim - 3.0 * cosisq))};
      const double f542 {29.53125 * sinim
        * (2.0 - 8.0 * cosim + cosisq * (-12.0 + 8.0 * cosim + 10.0 * cosisq))};
      const double f543 {29.53125 * sinim
        * (-2.0 - 8.0 * cosim + cosisq * (12.0 + 8.0 * cosim - 10.0 * cosisq))};
      const double xno2 {nm * nm};
      const double ainv2 {aonv * aonv};
      double temp1 {3.0 * xno2 * ainv2};
      double temp {temp1 * root22};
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
      sat.xlamo = std::fmod(
        sat.mo + sat.nodeo + sat.nodeo - theta - theta, kTwoPi);
      sat.xfact = sat.mdot + sat.dmdt
        + 2.0 * (sat.nodedot + sat.dnodt - rptim) - sat.no_unkozai;
      em = emo;
      emsq = emsqo;
    }
    if (sat.irez == 1)
    {
      const double g200 {1.0 + emsq * (-2.5 + 0.8125 * emsq)};
      const double g310 {1.0 + 2.0 * emsq};
      const double g300 {1.0 + emsq * (-6.0 + 6.60937 * emsq)};
      const double f220 {0.75 * (1.0 + cosim) * (1.0 + cosim)};
      const double f311 {
        0.9375 * sinim * sinim * (1.0 + 3.0 * cosim) - 0.75 * (1.0 + cosim)};
      double f330 {1.0 + cosim};
      f330 = 1.875 * f330 * f330 * f330;
      sat.del1 = 3.0 * nm * nm * aonv * aonv;
      sat.del2 = 2.0 * sat.del1 * f220 * g200 * q22;
      sat.del3 = 3.0 * sat.del1 * f330 * g300 * q33 * aonv;
      sat.del1 *= f311 * g310 * q31 * aonv;
      sat.xlamo = std::fmod(sat.mo + sat.nodeo + sat.argpo - theta, kTwoPi);
      sat.xfact = sat.mdot + xpidot - rptim + sat.dmdt + sat.domdt + sat.dnodt
        - sat.no_unkozai;
    }
    sat.xli = sat.xlamo;
    sat.xni = sat.no_unkozai;
    sat.atime = 0.0;
  }
}

inline void dspace(
  Record& sat,
  const double t,
  const double tc,
  double& em,
  double& argpm,
  double& inclm,
  double& mm,
  double& nodem,
  double& nm)
{
  const double fasx2 {0.13130908};
  const double fasx4 {2.8843198};
  const double fasx6 {0.37448087};
  const double g22 {5.7686396};
  const double g32 {0.95240898};
  const double g44 {1.8014998};
  const double g52 {1.0508330};
  const double g54 {4.4108898};
  const double rptim {4.37526908801129966e-3};
  const double stepp {720.0};
  const double stepn {-720.0};
  const double step2 {259200.0};
  const double theta {std::fmod(sat.gsto + tc * rptim, kTwoPi)};
  em += sat.dedt * t;
  inclm += sat.didt * t;
  argpm += sat.domdt * t;
  nodem += sat.dnodt * t;
  mm += sat.dmdt * t;
  if (sat.irez == 0)
  {
    return;
  }
  if (sat.atime == 0.0 || t * sat.atime <= 0.0 || std::fabs(t) < std::fabs(sat.atime))
  {
    sat.atime = 0.0;
    sat.xni = sat.no_unkozai;
    sat.xli = sat.xlamo;
  }
  const double delt {t > 0.0 ? stepp : stepn};
  double ft {0.0};
  double xldot {0.0};
  double xndt {0.0};
  double xnddt {0.0};
  int iretn {381};
  while (iretn == 381)
  {
    if (sat.irez != 2)
    {
      xndt = sat.del1 * std::sin(sat.xli - fasx2)
        + sat.del2 * std::sin(2.0 * (sat.xli - fasx4))
        + sat.del3 * std::sin(3.0 * (sat.xli - fasx6));
      xldot = sat.xni + sat.xfact;
      xnddt = sat.del1 * std::cos(sat.xli - fasx2)
        + 2.0 * sat.del2 * std::cos(2.0 * (sat.xli - fasx4))
        + 3.0 * sat.del3 * std::cos(3.0 * (sat.xli - fasx6));
      xnddt *= xldot;
    }
    else
    {
      const double xomi {sat.argpo + sat.argpdot * sat.atime};
      const double x2omi {xomi + xomi};
      const double x2li {sat.xli + sat.xli};
      xndt = sat.d2201 * std::sin(x2omi + sat.xli - g22)
        + sat.d2211 * std::sin(sat.xli - g22)
        + sat.d3210 * std::sin(xomi + sat.xli - g32)
        + sat.d3222 * std::sin(-xomi + sat.xli - g32)
        + sat.d4410 * std::sin(x2omi + x2li - g44)
        + sat.d4422 * std::sin(x2li - g44)
        + sat.d5220 * std::sin(xomi + sat.xli - g52)
        + sat.d5232 * std::sin(-xomi + sat.xli - g52)
        + sat.d5421 * std::sin(xomi + x2li - g54)
        + sat.d5433 * std::sin(-xomi + x2li - g54);
      xldot = sat.xni + sat.xfact;
      xnddt = sat.d2201 * std::cos(x2omi + sat.xli - g22)
        + sat.d2211 * std::cos(sat.xli - g22)
        + sat.d3210 * std::cos(xomi + sat.xli - g32)
        + sat.d3222 * std::cos(-xomi + sat.xli - g32)
        + sat.d5220 * std::cos(xomi + sat.xli - g52)
        + sat.d5232 * std::cos(-xomi + sat.xli - g52)
        + 2.0 * (sat.d4410 * std::cos(x2omi + x2li - g44)
          + sat.d4422 * std::cos(x2li - g44)
          + sat.d5421 * std::cos(xomi + x2li - g54)
          + sat.d5433 * std::cos(-xomi + x2li - g54));
      xnddt *= xldot;
    }
    if (std::fabs(t - sat.atime) >= stepp)
    {
      iretn = 381;
    }
    else
    {
      ft = t - sat.atime;
      iretn = 0;
    }
    if (iretn == 381)
    {
      sat.xli += xldot * delt + xndt * step2;
      sat.xni += xndt * delt + xnddt * step2;
      sat.atime += delt;
    }
  }
  nm = sat.xni + xndt * ft + xnddt * ft * ft * 0.5;
  const double xl {sat.xli + xldot * ft + xndt * ft * ft * 0.5};
  if (sat.irez != 1)
  {
    mm = xl - 2.0 * nodem + 2.0 * theta;
  }
  else
  {
    mm = xl - nodem - argpm + theta;
  }
  nm = sat.no_unkozai + (nm - sat.no_unkozai);
}

inline TemeState zeros(const int error)
{
  return TemeState {Vector3 {}, Vector3 {}, error};
}

inline TemeState sgp4(Record& sat, const double tsince)
{
  const double x2o3 {2.0 / 3.0};
  const double vkmpersec {sat.radius_earth_km * sat.xke / 60.0};
  sat.t = tsince;
  sat.error = kErrorNone;
  const double xmdf {sat.mo + sat.mdot * sat.t};
  const double argpdf {sat.argpo + sat.argpdot * sat.t};
  const double nodedf {sat.nodeo + sat.nodedot * sat.t};
  double argpm {argpdf};
  double mm {xmdf};
  const double t2 {sat.t * sat.t};
  double nodem {nodedf + sat.nodecf * t2};
  double tempa {1.0 - sat.cc1 * sat.t};
  double tempe {sat.bstar * sat.cc4 * sat.t};
  double templ {sat.t2cof * t2};
  if (sat.isimp != 1)
  {
    const double delomg {sat.omgcof * sat.t};
    const double delmtemp {1.0 + sat.eta * std::cos(xmdf)};
    const double delm {sat.xmcof * (delmtemp * delmtemp * delmtemp - sat.delmo)};
    const double temp {delomg + delm};
    mm = xmdf + temp;
    argpm = argpdf - temp;
    const double t3 {t2 * sat.t};
    const double t4 {t3 * sat.t};
    tempa = tempa - sat.d2 * t2 - sat.d3 * t3 - sat.d4 * t4;
    tempe += sat.bstar * sat.cc5 * (std::sin(mm) - sat.sinmao);
    templ += sat.t3cof * t3 + t4 * (sat.t4cof + sat.t * sat.t5cof);
  }
  double nm {sat.no_unkozai};
  double em {sat.ecco};
  double inclm {sat.inclo};
  if (sat.method == 'd')
  {
    dspace(sat, sat.t, sat.t, em, argpm, inclm, mm, nodem, nm);
  }
  if (nm <= 0.0)
  {
    sat.error = kErrorMeanMotion;
    return zeros(sat.error);
  }
  const double am {std::pow(sat.xke / nm, x2o3) * tempa * tempa};
  nm = sat.xke / std::pow(am, 1.5);
  em -= tempe;
  if (em >= 1.0 || em < -0.001)
  {
    sat.error = kErrorMeanEccentricity;
    return zeros(sat.error);
  }
  if (em < 1.0e-6)
  {
    em = 1.0e-6;
  }
  mm += sat.no_unkozai * templ;
  double xlm {mm + argpm + nodem};
  nodem = std::fmod(nodem, kTwoPi);
  argpm = std::fmod(argpm, kTwoPi);
  xlm = std::fmod(xlm, kTwoPi);
  mm = std::fmod(xlm - argpm - nodem, kTwoPi);
  const double sinim {std::sin(inclm)};
  const double cosim {std::cos(inclm)};
  double ep {em};
  double xincp {inclm};
  double argpp {argpm};
  double nodep {nodem};
  double mp {mm};
  if (sat.method == 'd')
  {
    dpper(sat, sat.t, 'n', ep, xincp, nodep, argpp, mp);
    if (xincp < 0.0)
    {
      xincp = -xincp;
      nodep += std::numbers::pi;
      argpp -= std::numbers::pi;
    }
    if (ep < 0.0 || ep > 1.0)
    {
      sat.error = kErrorPerturbedEccentricity;
      return zeros(sat.error);
    }
  }
  double sinip {sinim};
  double cosip {cosim};
  if (sat.method == 'd')
  {
    sinip = std::sin(xincp);
    cosip = std::cos(xincp);
    sat.aycof = -0.5 * sat.j3oj2 * sinip;
    if (std::fabs(cosip + 1.0) > 1.5e-12)
    {
      sat.xlcof = -0.25 * sat.j3oj2 * sinip * (3.0 + 5.0 * cosip) / (1.0 + cosip);
    }
    else
    {
      sat.xlcof = -0.25 * sat.j3oj2 * sinip * (3.0 + 5.0 * cosip) / kTemp4;
    }
  }
  const double axnl {ep * std::cos(argpp)};
  const double ay_scale {1.0 / (am * (1.0 - ep * ep))};
  const double aynl {ep * std::sin(argpp) + ay_scale * sat.aycof};
  const double xl {mp + argpp + nodep + ay_scale * sat.xlcof * axnl};
  const double u {std::fmod(xl - nodep, kTwoPi)};
  double eo1 {u};
  double tem5 {9999.9};
  int ktr {1};
  double sineo1 {0.0};
  double coseo1 {0.0};
  while (std::fabs(tem5) >= 1.0e-12 && ktr <= 10)
  {
    sineo1 = std::sin(eo1);
    coseo1 = std::cos(eo1);
    tem5 = 1.0 - coseo1 * axnl - sineo1 * aynl;
    tem5 = (u - aynl * coseo1 + axnl * sineo1 - eo1) / tem5;
    if (std::fabs(tem5) >= 0.95)
    {
      tem5 = tem5 > 0.0 ? 0.95 : -0.95;
    }
    eo1 += tem5;
    ++ktr;
  }
  const double ecose {axnl * coseo1 + aynl * sineo1};
  const double esine {axnl * sineo1 - aynl * coseo1};
  const double el2 {axnl * axnl + aynl * aynl};
  const double pl {am * (1.0 - el2)};
  if (pl < 0.0)
  {
    sat.error = kErrorSemiLatusRectum;
    return zeros(sat.error);
  }
  const double rl {am * (1.0 - ecose)};
  const double rdotl {std::sqrt(am) * esine / rl};
  const double rvdotl {std::sqrt(pl) / rl};
  const double betal {std::sqrt(1.0 - el2)};
  const double temp {esine / (1.0 + betal)};
  const double sinu {am / rl * (sineo1 - aynl - axnl * temp)};
  const double cosu {am / rl * (coseo1 - axnl + aynl * temp)};
  double su {std::atan2(sinu, cosu)};
  const double sin2u {(cosu + cosu) * sinu};
  const double cos2u {1.0 - 2.0 * sinu * sinu};
  const double inv_pl {1.0 / pl};
  const double temp1 {0.5 * sat.j2 * inv_pl};
  const double temp2 {temp1 * inv_pl};
  if (sat.method == 'd')
  {
    const double cosisq {cosip * cosip};
    sat.con41 = 3.0 * cosisq - 1.0;
    sat.x1mth2 = 1.0 - cosisq;
    sat.x7thm1 = 7.0 * cosisq - 1.0;
  }
  const double mrt {rl * (1.0 - 1.5 * temp2 * betal * sat.con41)
    + 0.5 * temp1 * sat.x1mth2 * cos2u};
  su -= 0.25 * temp2 * sat.x7thm1 * sin2u;
  const double xnode {nodep + 1.5 * temp2 * cosip * sin2u};
  const double xinc {xincp + 1.5 * temp2 * cosip * sinip * cos2u};
  const double mvt {rdotl - nm * temp1 * sat.x1mth2 * sin2u / sat.xke};
  const double rvdot {
    rvdotl + nm * temp1 * (sat.x1mth2 * cos2u + 1.5 * sat.con41) / sat.xke};
  const double sinsu {std::sin(su)};
  const double cossu {std::cos(su)};
  const double snod {std::sin(xnode)};
  const double cnod {std::cos(xnode)};
  const double sini {std::sin(xinc)};
  const double cosi {std::cos(xinc)};
  const double xmx {-snod * cosi};
  const double xmy {cnod * cosi};
  const double ux {xmx * sinsu + cnod * cossu};
  const double uy {xmy * sinsu + snod * cossu};
  const double uz {sini * sinsu};
  const double vx {xmx * cossu - cnod * sinsu};
  const double vy {xmy * cossu - snod * sinsu};
  const double vz {sini * cossu};
  TemeState state {
    Vector3 {mrt * ux * sat.radius_earth_km,
      mrt * uy * sat.radius_earth_km,
      mrt * uz * sat.radius_earth_km},
    Vector3 {(mvt * ux + rvdot * vx) * vkmpersec,
      (mvt * uy + rvdot * vy) * vkmpersec,
      (mvt * uz + rvdot * vz) * vkmpersec},
    kErrorNone};
  if (mrt < 1.0)
  {
    sat.error = kErrorDecayed;
    state.error = kErrorDecayed;
  }
  return state;
}

inline void sgp4init(Record& sat, const GravConst grav, const OperationMode mode)
{
  const GravConstants constants {constants_for(grav)};
  sat.operationmode = mode_code(mode);
  sat.init = 'y';
  sat.t = 0.0;
  sat.error = 0;
  sat.method = 'n';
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
  const InitAux aux {init_aux(sat)};
  const double ss {78.0 / sat.radius_earth_km + 1.0};
  const double qzms2t_temp {(120.0 - 78.0) / sat.radius_earth_km};
  const double qzms2t {fourth(qzms2t_temp)};
  const double x2o3 {2.0 / 3.0};
  if (aux.omeosq >= 0.0 || sat.no_unkozai >= 0.0)
  {
    sat.isimp = 0;
    if (aux.rp < (220.0 / sat.radius_earth_km + 1.0))
    {
      sat.isimp = 1;
    }
    double sfour {ss};
    double qzms24 {qzms2t};
    const double perigee {(aux.rp - 1.0) * sat.radius_earth_km};
    if (perigee < 156.0)
    {
      sfour = perigee - 78.0;
      if (perigee < 98.0)
      {
        sfour = 20.0;
      }
      const double qzms24_temp {(120.0 - sfour) / sat.radius_earth_km};
      qzms24 = fourth(qzms24_temp);
      sfour = sfour / sat.radius_earth_km + 1.0;
    }
    const double pinvsq {1.0 / aux.posq};
    const double tsi {1.0 / (aux.ao - sfour)};
    sat.eta = aux.ao * sat.ecco * tsi;
    const double etasq {sat.eta * sat.eta};
    const double eeta {sat.ecco * sat.eta};
    const double psisq {std::fabs(1.0 - etasq)};
    const double coef {qzms24 * fourth(tsi)};
    const double coef1 {coef / std::pow(psisq, 3.5)};
    const double cc2 {coef1 * sat.no_unkozai
      * (aux.ao * (1.0 + 1.5 * etasq + eeta * (4.0 + etasq))
        + 0.375 * sat.j2 * tsi / psisq * sat.con41
          * (8.0 + 3.0 * etasq * (8.0 + etasq)))};
    sat.cc1 = sat.bstar * cc2;
    double cc3 {0.0};
    if (sat.ecco > 1.0e-4)
    {
      cc3 = -2.0 * coef * tsi * sat.j3oj2 * sat.no_unkozai * aux.sinio / sat.ecco;
    }
    sat.x1mth2 = 1.0 - aux.cosio2;
    sat.cc4 = 2.0 * sat.no_unkozai * coef1 * aux.ao * aux.omeosq
      * (sat.eta * (2.0 + 0.5 * etasq) + sat.ecco * (0.5 + 2.0 * etasq)
        - sat.j2 * tsi / (aux.ao * psisq)
          * (-3.0 * sat.con41 * (1.0 - 2.0 * eeta + etasq * (1.5 - 0.5 * eeta))
            + 0.75 * sat.x1mth2 * (2.0 * etasq - eeta * (1.0 + etasq))
              * std::cos(2.0 * sat.argpo)));
    sat.cc5 = 2.0 * coef1 * aux.ao * aux.omeosq
      * (1.0 + 2.75 * (etasq + eeta) + eeta * etasq);
    const double cosio4 {aux.cosio2 * aux.cosio2};
    const double temp1 {1.5 * sat.j2 * pinvsq * sat.no_unkozai};
    const double temp2 {0.5 * temp1 * sat.j2 * pinvsq};
    const double temp3 {-0.46875 * sat.j4 * pinvsq * pinvsq * sat.no_unkozai};
    sat.mdot = sat.no_unkozai + 0.5 * temp1 * aux.rteosq * sat.con41
      + 0.0625 * temp2 * aux.rteosq * (13.0 - 78.0 * aux.cosio2 + 137.0 * cosio4);
    sat.argpdot = -0.5 * temp1 * aux.con42
      + 0.0625 * temp2 * (7.0 - 114.0 * aux.cosio2 + 395.0 * cosio4)
      + temp3 * (3.0 - 36.0 * aux.cosio2 + 49.0 * cosio4);
    const double xhdot1 {-temp1 * aux.cosio};
    sat.nodedot = xhdot1
      + (0.5 * temp2 * (4.0 - 19.0 * aux.cosio2)
        + 2.0 * temp3 * (3.0 - 7.0 * aux.cosio2)) * aux.cosio;
    const double xpidot {sat.argpdot + sat.nodedot};
    sat.omgcof = sat.bstar * cc3 * std::cos(sat.argpo);
    sat.xmcof = 0.0;
    if (sat.ecco > 1.0e-4)
    {
      sat.xmcof = -x2o3 * coef * sat.bstar / eeta;
    }
    sat.nodecf = 3.5 * aux.omeosq * xhdot1 * sat.cc1;
    sat.t2cof = 1.5 * sat.cc1;
    if (std::fabs(aux.cosio + 1.0) > 1.5e-12)
    {
      sat.xlcof = -0.25 * sat.j3oj2 * aux.sinio * (3.0 + 5.0 * aux.cosio)
        / (1.0 + aux.cosio);
    }
    else
    {
      sat.xlcof = -0.25 * sat.j3oj2 * aux.sinio * (3.0 + 5.0 * aux.cosio) / kTemp4;
    }
    sat.aycof = -0.5 * sat.j3oj2 * aux.sinio;
    const double delmotemp {1.0 + sat.eta * std::cos(sat.mo)};
    sat.delmo = delmotemp * delmotemp * delmotemp;
    sat.sinmao = std::sin(sat.mo);
    sat.x7thm1 = 7.0 * aux.cosio2 - 1.0;
    if ((kTwoPi / sat.no_unkozai) >= 225.0)
    {
      sat.method = 'd';
      sat.isimp = 1;
      const double tc {0.0};
      const DeepCommon common {dscom(
        sat.epoch_1950, sat.ecco, sat.argpo, tc, sat.inclo, sat.nodeo, sat.no_unkozai)};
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
      double ep {sat.ecco};
      double inclp {sat.inclo};
      double nodep {sat.nodeo};
      double argpp {sat.argpo};
      double mp {sat.mo};
      dpper(sat, sat.t, 'y', ep, inclp, nodep, argpp, mp);
      sat.ecco = ep;
      sat.inclo = inclp;
      sat.nodeo = nodep;
      sat.argpo = argpp;
      sat.mo = mp;
      dsinit(sat, common, tc, xpidot);
    }
    if (sat.isimp != 1)
    {
      const double cc1sq {sat.cc1 * sat.cc1};
      sat.d2 = 4.0 * aux.ao * tsi * cc1sq;
      const double temp {sat.d2 * tsi * sat.cc1 / 3.0};
      sat.d3 = (17.0 * aux.ao + sfour) * temp;
      sat.d4 = 0.5 * temp * aux.ao * tsi * (221.0 * aux.ao + 31.0 * sfour) * sat.cc1;
      sat.t3cof = sat.d2 + 2.0 * cc1sq;
      sat.t4cof = 0.25 * (3.0 * sat.d3 + sat.cc1 * (12.0 * sat.d2 + 10.0 * cc1sq));
      sat.t5cof = 0.2 * (3.0 * sat.d4 + 12.0 * sat.cc1 * sat.d3
        + 6.0 * sat.d2 * sat.d2 + 15.0 * cc1sq * (2.0 * sat.d2 + cc1sq));
    }
  }
  const TemeState epoch_state {sgp4(sat, 0.0)};
  (void)epoch_state;
  sat.init = 'n';
}

inline std::string_view trim(std::string_view text)
{
  while (!text.empty() && (text.front() == ' ' || text.front() == '_'))
  {
    text.remove_prefix(1);
  }
  while (!text.empty() && text.back() == ' ')
  {
    text.remove_suffix(1);
  }
  return text;
}

inline bool parse_f64(std::string_view text, double& out)
{
  text = trim(text);
  if (!text.empty() && text.front() == '+')
  {
    text.remove_prefix(1);
  }
  if (text.empty())
  {
    return false;
  }
  const char* const begin {text.data()};
  const char* const end {text.data() + text.size()};
  const std::from_chars_result result {std::from_chars(begin, end, out)};
  return result.ec == std::errc {} && result.ptr == end;
}

inline bool parse_i32(std::string_view text, int& out)
{
  text = trim(text);
  if (!text.empty() && text.front() == '+')
  {
    text.remove_prefix(1);
  }
  if (text.empty())
  {
    return false;
  }
  const char* const begin {text.data()};
  const char* const end {text.data() + text.size()};
  const std::from_chars_result result {std::from_chars(begin, end, out)};
  return result.ec == std::errc {} && result.ptr == end;
}

inline bool pad_line(std::string_view line, std::array<char, 130>& out, std::string& error)
{
  out.fill(' ');
  for (const char character : line)
  {
    if (static_cast<unsigned char>(character) > 127U)
    {
      error = "TLE line is not ASCII";
      return false;
    }
  }
  const std::size_t count {line.size() < out.size() ? line.size() : out.size()};
  for (std::size_t index {0}; index < count; ++index)
  {
    out[index] = line[index];
  }
  return true;
}

inline bool load_tle(
  std::string_view line1_in,
  std::string_view line2_in,
  Record& sat,
  std::string& error)
{
  std::array<char, 130> raw1 {};
  std::array<char, 130> raw2 {};
  if (!pad_line(line1_in, raw1, error) || !pad_line(line2_in, raw2, error))
  {
    return false;
  }
  for (int index {10}; index <= 15; ++index)
  {
    if (raw1[static_cast<std::size_t>(index)] == ' ')
    {
      raw1[static_cast<std::size_t>(index)] = '_';
    }
  }
  if (raw1[44] != ' ')
  {
    raw1[43] = raw1[44];
  }
  raw1[44] = '.';
  if (raw1[7] == ' ')
  {
    raw1[7] = 'U';
  }
  if (raw1[9] == ' ')
  {
    raw1[9] = '.';
  }
  for (int index {45}; index <= 49; ++index)
  {
    if (raw1[static_cast<std::size_t>(index)] == ' ')
    {
      raw1[static_cast<std::size_t>(index)] = '0';
    }
  }
  if (raw1[51] == ' ')
  {
    raw1[51] = '0';
  }
  if (raw1[53] != ' ')
  {
    raw1[52] = raw1[53];
  }
  raw1[53] = '.';
  raw2[25] = '.';
  for (int index {26}; index <= 32; ++index)
  {
    if (raw2[static_cast<std::size_t>(index)] == ' ')
    {
      raw2[static_cast<std::size_t>(index)] = '0';
    }
  }
  if (raw1[62] == ' ')
  {
    raw1[62] = '0';
  }
  if (raw1[68] == ' ')
  {
    raw1[68] = '0';
  }
  const std::string line1(raw1.begin(), raw1.end());
  const std::string line2(raw2.begin(), raw2.end());
  int card {0};
  if (!parse_i32(std::string_view(line1).substr(0, 1), card)
    || !parse_i32(std::string_view(line2).substr(0, 1), card))
  {
    error = "TLE line number";
    return false;
  }
  auto fail = [&error](const char* name) {
    error = std::string("TLE ") + name;
    return false;
  };
  int epoch_year {0};
  double epoch_day {0.0};
  double ndot {0.0};
  double nddot {0.0};
  int nexp {0};
  double bstar {0.0};
  int ibexp {0};
  double inclination {0.0};
  double raan {0.0};
  double eccentricity {0.0};
  double argument {0.0};
  double anomaly {0.0};
  double motion {0.0};
  if (!parse_i32(std::string_view(line1).substr(18, 2), epoch_year))
  {
    return fail("epoch year");
  }
  if (!parse_f64(std::string_view(line1).substr(20, 12), epoch_day))
  {
    return fail("epoch day");
  }
  if (!parse_f64(std::string_view(line1).substr(33, 10), ndot))
  {
    return fail("ndot");
  }
  if (!parse_f64(std::string_view(line1).substr(43, 7), nddot))
  {
    return fail("nddot");
  }
  if (!parse_i32(std::string_view(line1).substr(50, 2), nexp))
  {
    return fail("nddot exponent");
  }
  if (!parse_f64(std::string_view(line1).substr(52, 7), bstar))
  {
    return fail("bstar");
  }
  if (!parse_i32(std::string_view(line1).substr(59, 2), ibexp))
  {
    return fail("bstar exponent");
  }
  if (!parse_f64(std::string_view(line2).substr(8, 8), inclination))
  {
    return fail("inclination");
  }
  if (!parse_f64(std::string_view(line2).substr(17, 8), raan))
  {
    return fail("right ascension");
  }
  if (!parse_f64(std::string_view(line2).substr(25, 8), eccentricity))
  {
    return fail("eccentricity");
  }
  if (!parse_f64(std::string_view(line2).substr(34, 8), argument))
  {
    return fail("argument of perigee");
  }
  if (!parse_f64(std::string_view(line2).substr(43, 8), anomaly))
  {
    return fail("mean anomaly");
  }
  if (!parse_f64(std::string_view(line2).substr(51, 12), motion))
  {
    return fail("mean motion");
  }
  sat.satnum = std::string(trim(std::string_view(line2).substr(2, 5)));
  sat.epoch_year = full_year(epoch_year);
  sat.epoch_day = epoch_day;
  sat.ndot = ndot / (kXpdotp * 1440.0);
  sat.nddot = nddot * pow10_int(nexp) / (kXpdotp * 1440.0 * 1440.0);
  sat.bstar = bstar * pow10_int(ibexp);
  sat.inclo = inclination * kDegToRad;
  sat.nodeo = raan * kDegToRad;
  sat.ecco = eccentricity;
  sat.argpo = argument * kDegToRad;
  sat.mo = anomaly * kDegToRad;
  sat.no_kozai = motion / kXpdotp;
  sat.epoch_1950 = epoch_days_from_1950(epoch_year, epoch_day);
  return true;
}

} // namespace detail

/// Initialized SGP4/SDP4 record. Propagation updates the deep-space integrator.
class Satellite
{
  public:

    static std::optional<Satellite> from_tle(
      const std::string_view line1,
      const std::string_view line2,
      std::string& error,
      const OperationMode mode = OperationMode::Afspc,
      const GravConst grav = GravConst::Wgs72)
    {
      detail::Record rec {};
      if (!detail::load_tle(line1, line2, rec, error))
      {
        return std::nullopt;
      }
      detail::sgp4init(rec, grav, mode);
      error.clear();
      return Satellite {std::move(rec), grav, mode};
    }

    static std::optional<Satellite> from_elements(
      const MeanElements& elements,
      std::string& error,
      const OperationMode mode = OperationMode::Afspc,
      const GravConst grav = GravConst::Wgs72)
    {
      const double fields[] {
        elements.epoch_day,
        elements.bstar,
        elements.inclination_rad,
        elements.raan_rad,
        elements.eccentricity,
        elements.argument_of_perigee_rad,
        elements.mean_anomaly_rad,
        elements.mean_motion_rev_per_day,
        elements.ndot_rev_per_day2,
        elements.nddot_rev_per_day3};
      for (const double value : fields)
      {
        if (!std::isfinite(value))
        {
          error = "mean elements are not finite";
          return std::nullopt;
        }
      }
      detail::Record rec {};
      if (elements.satellite_number.has_value())
      {
        rec.satnum = *elements.satellite_number;
      }
      rec.epoch_year = detail::full_year(elements.epoch_year);
      rec.epoch_day = elements.epoch_day;
      rec.bstar = elements.bstar;
      rec.inclo = elements.inclination_rad;
      rec.nodeo = elements.raan_rad;
      rec.ecco = elements.eccentricity;
      rec.argpo = elements.argument_of_perigee_rad;
      rec.mo = elements.mean_anomaly_rad;
      rec.no_kozai = elements.mean_motion_rev_per_day / kXpdotp;
      rec.ndot = elements.ndot_rev_per_day2 / (kXpdotp * 1440.0);
      rec.nddot = elements.nddot_rev_per_day3 / (kXpdotp * 1440.0 * 1440.0);
      rec.epoch_1950 = detail::epoch_days_from_1950(
        elements.epoch_year, elements.epoch_day);
      detail::sgp4init(rec, grav, mode);
      error.clear();
      return Satellite {std::move(rec), grav, mode};
    }

    GravConst grav_const() const
    {
      return grav_;
    }

    OperationMode operation_mode() const
    {
      return mode_;
    }

    GravConstants constants() const
    {
      return constants_for(grav_);
    }

    const std::string& satellite_number() const
    {
      return rec_.satnum;
    }

    /// Minutes from the element epoch. Position is TEME km, velocity TEME km/s.
    /// The Vallado error code is on the returned state and is not dropped.
    TemeState propagate(const double minutes_from_epoch)
    {
      return detail::sgp4(rec_, minutes_from_epoch);
    }

    /// SGP4 cannot apply a maneuver. The record is not changed.
    bool propagate_with_maneuver(
      const double /*minutes_from_epoch*/,
      const Maneuver& /*maneuver*/,
      TemeState& /*state*/) const
    {
      return false;
    }

  private:

    detail::Record rec_;
    GravConst grav_;
    OperationMode mode_;

    Satellite(detail::Record rec, const GravConst grav, const OperationMode mode):
      rec_(std::move(rec)),
      grav_(grav),
      mode_(mode)
    {}
};

} // namespace Sgp4
} // namespace Astrodynamics

#endif // ASTRODYNAMICS_SGP4_H
