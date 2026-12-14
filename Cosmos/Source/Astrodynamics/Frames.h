#ifndef ASTRODYNAMICS_FRAMES_H
#define ASTRODYNAMICS_FRAMES_H

#include "Algebra/Modules/Vectors/Vector3.h"
#include "Astrodynamics/SatelliteModels.h"

#include <cmath>
#include <concepts>
#include <numbers>
#include <stdexcept>

namespace Astrodynamics
{
namespace Frames
{

template <std::floating_point Field = double>
using Vector3 = Algebra::Modules::Vectors::Vector3<Field>;

inline constexpr int iau1980_term_count {106};
inline constexpr int iau1980_four_term_count {4};

/// EGM96 equatorial radius, meters.
template <std::floating_point Field = double>
inline constexpr Field egm96_equatorial_radius_meters()
{
  return static_cast<Field>(6378136.3);
}

/// EGM96 flattening, 1/298.257.
template <std::floating_point Field = double>
inline constexpr Field egm96_flattening()
{
  return static_cast<Field>(1) / static_cast<Field>(298.257);
}

/// IAU 1976 precession angles, radians.
template <std::floating_point Field = double>
struct PrecessionAngles
{
  Field zeta;
  Field theta;
  Field z;
};

/// IAU 1980 nutation angles, radians.
/// obliquity is the true obliquity, mean obliquity plus delta epsilon.
template <std::floating_point Field = double>
struct NutationAngles
{
  Field delta_psi;
  Field delta_epsilon;
  Field mean_obliquity;
  Field obliquity;
  Field equation_of_equinoxes;
};

/// Position and velocity in one frame. Length units are the caller's.
template <std::floating_point Field = double>
struct CartesianState
{
  Vector3<Field> position;
  Vector3<Field> velocity;
};

/// Geodetic latitude, longitude, and height. Angles are radians.
template <std::floating_point Field = double>
struct GeodeticPosition
{
  Field latitude;
  Field longitude;
  Field height;
};

/// Epoch angles and rates for an Earth-fixed conversion.
///
/// Precession and nutation use Julian centuries of TT. Sidereal time uses
/// Julian centuries of UT1. The nominal rate defaults to the IERS constant.
/// Pass SatelliteModels::earth_rotation_rate_iau_1980 for the older rate.
template <std::floating_point Field = double>
struct EarthOrientation
{
  Field julian_centuries_tt {};
  Field julian_centuries_ut1 {};
  Field length_of_day_seconds {};
  Field polar_motion_x {};
  Field polar_motion_y {};
  int nutation_terms {iau1980_term_count};
  Field delta_psi_correction {};
  Field delta_epsilon_correction {};
  Field nominal_rotation_rate {SatelliteModels::earth_rotation_rate_iers<Field>()};
};

namespace detail
{

struct Iau1980Term
{
  int multipliers[5];
  double sine;
  double sine_rate;
  double cosine;
  double cosine_rate;
};

/// Multipliers of (l, l', F, D, Omega) and (A, B, C, D) in 0.0001 arcseconds.
inline constexpr Iau1980Term kIau1980Terms[] {
  {{0, 0, 0, 0, 1}, -171996.0, -174.2, 92025.0, 8.9},
  {{0, 0, 2, -2, 2}, -13187.0, -1.6, 5736.0, -3.1},
  {{0, 0, 2, 0, 2}, -2274.0, -0.2, 977.0, -0.5},
  {{0, 0, 0, 0, 2}, 2062.0, 0.2, -895.0, 0.5},
  {{0, 1, 0, 0, 0}, 1426.0, -3.4, 54.0, -0.1},
  {{1, 0, 0, 0, 0}, 712.0, 0.1, -7.0, 0.0},
  {{0, 1, 2, -2, 2}, -517.0, 1.2, 224.0, -0.6},
  {{0, 0, 2, 0, 1}, -386.0, -0.4, 200.0, 0.0},
  {{1, 0, 2, 0, 2}, -301.0, 0.0, 129.0, -0.1},
  {{0, -1, 2, -2, 2}, 217.0, -0.5, -95.0, 0.3},
  {{1, 0, 0, -2, 0}, -158.0, 0.0, -1.0, 0.0},
  {{0, 0, 2, -2, 1}, 129.0, 0.1, -70.0, 0.0},
  {{-1, 0, 2, 0, 2}, 123.0, 0.0, -53.0, 0.0},
  {{1, 0, 0, 0, 1}, 63.0, 0.1, -33.0, 0.0},
  {{0, 0, 0, 2, 0}, 63.0, 0.0, -2.0, 0.0},
  {{-1, 0, 2, 2, 2}, -59.0, 0.0, 26.0, 0.0},
  {{-1, 0, 0, 0, 1}, -58.0, -0.1, 32.0, 0.0},
  {{1, 0, 2, 0, 1}, -51.0, 0.0, 27.0, 0.0},
  {{2, 0, 0, -2, 0}, 48.0, 0.0, 1.0, 0.0},
  {{-2, 0, 2, 0, 1}, 46.0, 0.0, -24.0, 0.0},
  {{0, 0, 2, 2, 2}, -38.0, 0.0, 16.0, 0.0},
  {{2, 0, 2, 0, 2}, -31.0, 0.0, 13.0, 0.0},
  {{2, 0, 0, 0, 0}, 29.0, 0.0, -1.0, 0.0},
  {{1, 0, 2, -2, 2}, 29.0, 0.0, -12.0, 0.0},
  {{0, 0, 2, 0, 0}, 26.0, 0.0, -1.0, 0.0},
  {{0, 0, 2, -2, 0}, -22.0, 0.0, 0.0, 0.0},
  {{-1, 0, 2, 0, 1}, 21.0, 0.0, -10.0, 0.0},
  {{0, 2, 0, 0, 0}, 17.0, -0.1, 0.0, 0.0},
  {{0, 2, 2, -2, 2}, -16.0, 0.1, 7.0, 0.0},
  {{-1, 0, 0, 2, 1}, 16.0, 0.0, -8.0, 0.0},
  {{0, 1, 0, 0, 1}, -15.0, 0.0, 9.0, 0.0},
  {{1, 0, 0, -2, 1}, -13.0, 0.0, 7.0, 0.0},
  {{0, -1, 0, 0, 1}, -12.0, 0.0, 6.0, 0.0},
  {{2, 0, -2, 0, 0}, 11.0, 0.0, 0.0, 0.0},
  {{-1, 0, 2, 2, 1}, -10.0, 0.0, 5.0, 0.0},
  {{1, 0, 2, 2, 2}, -8.0, 0.0, 3.0, 0.0},
  {{0, -1, 2, 0, 2}, -7.0, 0.0, 3.0, 0.0},
  {{0, 0, 2, 2, 1}, -7.0, 0.0, 3.0, 0.0},
  {{1, 1, 0, -2, 0}, -7.0, 0.0, 0.0, 0.0},
  {{0, 1, 2, 0, 2}, 7.0, 0.0, -3.0, 0.0},
  {{-2, 0, 0, 2, 1}, -6.0, 0.0, 3.0, 0.0},
  {{0, 0, 0, 2, 1}, -6.0, 0.0, 3.0, 0.0},
  {{2, 0, 2, -2, 2}, 6.0, 0.0, -3.0, 0.0},
  {{1, 0, 0, 2, 0}, 6.0, 0.0, 0.0, 0.0},
  {{1, 0, 2, -2, 1}, 6.0, 0.0, -3.0, 0.0},
  {{0, 0, 0, -2, 1}, -5.0, 0.0, 3.0, 0.0},
  {{0, -1, 2, -2, 1}, -5.0, 0.0, 3.0, 0.0},
  {{2, 0, 2, 0, 1}, -5.0, 0.0, 3.0, 0.0},
  {{1, -1, 0, 0, 0}, 5.0, 0.0, 0.0, 0.0},
  {{1, 0, 0, -1, 0}, -4.0, 0.0, 0.0, 0.0},
  {{0, 0, 0, 1, 0}, -4.0, 0.0, 0.0, 0.0},
  {{0, 1, 0, -2, 0}, -4.0, 0.0, 0.0, 0.0},
  {{1, 0, -2, 0, 0}, 4.0, 0.0, 0.0, 0.0},
  {{2, 0, 0, -2, 1}, 4.0, 0.0, -2.0, 0.0},
  {{0, 1, 2, -2, 1}, 4.0, 0.0, -2.0, 0.0},
  {{1, 1, 0, 0, 0}, -3.0, 0.0, 0.0, 0.0},
  {{1, -1, 0, -1, 0}, -3.0, 0.0, 0.0, 0.0},
  {{-1, -1, 2, 2, 2}, -3.0, 0.0, 1.0, 0.0},
  {{0, -1, 2, 2, 2}, -3.0, 0.0, 1.0, 0.0},
  {{1, -1, 2, 0, 2}, -3.0, 0.0, 1.0, 0.0},
  {{3, 0, 2, 0, 2}, -3.0, 0.0, 1.0, 0.0},
  {{-2, 0, 2, 0, 2}, -3.0, 0.0, 1.0, 0.0},
  {{1, 0, 2, 0, 0}, 3.0, 0.0, 0.0, 0.0},
  {{-1, 0, 2, 4, 2}, -2.0, 0.0, 1.0, 0.0},
  {{1, 0, 0, 0, 2}, -2.0, 0.0, 1.0, 0.0},
  {{-1, 0, 2, -2, 1}, -2.0, 0.0, 1.0, 0.0},
  {{0, -2, 2, -2, 1}, -2.0, 0.0, 1.0, 0.0},
  {{-2, 0, 0, 0, 1}, -2.0, 0.0, 1.0, 0.0},
  {{2, 0, 0, 0, 1}, 2.0, 0.0, -1.0, 0.0},
  {{3, 0, 0, 0, 0}, 2.0, 0.0, 0.0, 0.0},
  {{1, 1, 2, 0, 2}, 2.0, 0.0, -1.0, 0.0},
  {{0, 0, 2, 1, 2}, 2.0, 0.0, -1.0, 0.0},
  {{1, 0, 0, 2, 1}, -1.0, 0.0, 0.0, 0.0},
  {{1, 0, 2, 2, 1}, -1.0, 0.0, 1.0, 0.0},
  {{1, 1, 0, -2, 1}, -1.0, 0.0, 0.0, 0.0},
  {{0, 1, 0, 2, 0}, -1.0, 0.0, 0.0, 0.0},
  {{0, 1, 2, -2, 0}, -1.0, 0.0, 0.0, 0.0},
  {{0, 1, -2, 2, 0}, -1.0, 0.0, 0.0, 0.0},
  {{1, 0, -2, 2, 0}, -1.0, 0.0, 0.0, 0.0},
  {{1, 0, -2, -2, 0}, -1.0, 0.0, 0.0, 0.0},
  {{1, 0, 2, -2, 0}, -1.0, 0.0, 0.0, 0.0},
  {{1, 0, 0, -4, 0}, -1.0, 0.0, 0.0, 0.0},
  {{2, 0, 0, -4, 0}, -1.0, 0.0, 0.0, 0.0},
  {{0, 0, 2, 4, 2}, -1.0, 0.0, 0.0, 0.0},
  {{0, 0, 2, -1, 2}, -1.0, 0.0, 0.0, 0.0},
  {{-2, 0, 2, 4, 2}, -1.0, 0.0, 1.0, 0.0},
  {{2, 0, 2, 2, 2}, -1.0, 0.0, 0.0, 0.0},
  {{0, -1, 2, 0, 1}, -1.0, 0.0, 0.0, 0.0},
  {{0, 0, -2, 0, 1}, -1.0, 0.0, 0.0, 0.0},
  {{0, 0, 4, -2, 2}, 1.0, 0.0, 0.0, 0.0},
  {{0, 1, 0, 0, 2}, 1.0, 0.0, 0.0, 0.0},
  {{1, 1, 2, -2, 2}, 1.0, 0.0, -1.0, 0.0},
  {{3, 0, 2, -2, 2}, 1.0, 0.0, 0.0, 0.0},
  {{-2, 0, 2, 2, 2}, 1.0, 0.0, -1.0, 0.0},
  {{-1, 0, 0, 0, 2}, 1.0, 0.0, -1.0, 0.0},
  {{0, 0, -2, 2, 1}, 1.0, 0.0, 0.0, 0.0},
  {{0, 1, 2, 0, 1}, 1.0, 0.0, 0.0, 0.0},
  {{-1, 0, 4, 0, 2}, 1.0, 0.0, 0.0, 0.0},
  {{2, 1, 0, -2, 0}, 1.0, 0.0, 0.0, 0.0},
  {{2, 0, 0, 2, 0}, 1.0, 0.0, 0.0, 0.0},
  {{2, 0, 2, -2, 1}, 1.0, 0.0, -1.0, 0.0},
  {{2, 0, -2, 0, 1}, 1.0, 0.0, 0.0, 0.0},
  {{1, -1, 0, -2, 0}, 1.0, 0.0, 0.0, 0.0},
  {{-1, 0, 0, 1, 1}, 1.0, 0.0, 0.0, 0.0},
  {{-1, -1, 0, 2, 1}, 1.0, 0.0, 0.0, 0.0},
  {{0, 1, 0, 1, 0}, 1.0, 0.0, 0.0, 0.0},
};

static_assert(
  sizeof(kIau1980Terms) / sizeof(kIau1980Terms[0]) == iau1980_term_count);

template <std::floating_point Field>
Vector3<Field> cross(const Vector3<Field>& left, const Vector3<Field>& right)
{
  return Vector3<Field>{
    left.y() * right.z() - left.z() * right.y(),
    left.z() * right.x() - left.x() * right.z(),
    left.x() * right.y() - left.y() * right.x()};
}

template <std::floating_point Field>
Field polynomial(
  const Field t,
  const double constant,
  const double linear,
  const double quadratic,
  const double cubic)
{
  const Field t2 {t * t};
  return static_cast<Field>(constant)
    + static_cast<Field>(linear) * t
    + static_cast<Field>(quadratic) * t2
    + static_cast<Field>(cubic) * t2 * t;
}

template <std::floating_point Field>
Field degrees_to_radians(const Field degrees)
{
  const Field turn {static_cast<Field>(360)};
  Field wrapped {std::fmod(degrees, turn)};
  if (wrapped < static_cast<Field>(0))
  {
    wrapped += turn;
  }
  return wrapped * std::numbers::pi_v<Field> / static_cast<Field>(180);
}

template <std::floating_point Field>
struct FundamentalArguments
{
  Field moon_anomaly;
  Field sun_anomaly;
  Field moon_latitude;
  Field sun_elongation;
  Field moon_node;
};

template <std::floating_point Field>
FundamentalArguments<Field> fundamental_arguments(const Field t)
{
  return FundamentalArguments<Field>{
    degrees_to_radians(polynomial<Field>(
      t, 134.96298139, 1325.0 * 360.0 + 198.8673981, 0.0086972, 1.78e-5)),
    degrees_to_radians(polynomial<Field>(
      t, 357.52772333, 99.0 * 360.0 + 359.0503400, -0.0001603, -3.3e-6)),
    degrees_to_radians(polynomial<Field>(
      t, 93.27191028, 1342.0 * 360.0 + 82.0175381, -0.0036825, 3.1e-6)),
    degrees_to_radians(polynomial<Field>(
      t, 297.85036306, 1236.0 * 360.0 + 307.1114800, -0.0019142, 5.3e-6)),
    degrees_to_radians(polynomial<Field>(
      t, 125.04452222, -(5.0 * 360.0 + 134.1362608), 0.0020708, 2.2e-6))};
}

template <std::floating_point Field>
Field mean_obliquity(const Field t)
{
  return polynomial<Field>(t, 23.439291, -0.0130042, -1.64e-7, 5.04e-7)
    * std::numbers::pi_v<Field> / static_cast<Field>(180);
}

} // namespace detail

/// R1(angle), the Vallado rotation about x.
template <std::floating_point Field>
Vector3<Field> rotate_x(const Vector3<Field>& vector, const Field angle)
{
  const Field cosine {std::cos(angle)};
  const Field sine {std::sin(angle)};
  return Vector3<Field>{
    vector.x(),
    cosine * vector.y() + sine * vector.z(),
    -sine * vector.y() + cosine * vector.z()};
}

/// R2(angle), the Vallado rotation about y.
template <std::floating_point Field>
Vector3<Field> rotate_y(const Vector3<Field>& vector, const Field angle)
{
  const Field cosine {std::cos(angle)};
  const Field sine {std::sin(angle)};
  return Vector3<Field>{
    cosine * vector.x() - sine * vector.z(),
    vector.y(),
    sine * vector.x() + cosine * vector.z()};
}

/// R3(angle), the Vallado rotation about z.
template <std::floating_point Field>
Vector3<Field> rotate_z(const Vector3<Field>& vector, const Field angle)
{
  const Field cosine {std::cos(angle)};
  const Field sine {std::sin(angle)};
  return Vector3<Field>{
    cosine * vector.x() + sine * vector.y(),
    -sine * vector.x() + cosine * vector.y(),
    vector.z()};
}

/// IAU 1976 precession angles zeta, theta, z at Julian centuries of TT.
template <std::floating_point Field>
PrecessionAngles<Field> precession_angles(const Field julian_centuries)
{
  const Field t {julian_centuries};
  const Field t2 {t * t};
  const Field t3 {t2 * t};
  const Field arcsecond {
    std::numbers::pi_v<Field>
    / (static_cast<Field>(180) * static_cast<Field>(3600))};
  return PrecessionAngles<Field>{
    (static_cast<Field>(2306.2181) * t
      + static_cast<Field>(0.30188) * t2
      + static_cast<Field>(0.017998) * t3) * arcsecond,
    (static_cast<Field>(2004.3109) * t
      - static_cast<Field>(0.42665) * t2
      - static_cast<Field>(0.041833) * t3) * arcsecond,
    (static_cast<Field>(2306.2181) * t
      + static_cast<Field>(1.09468) * t2
      + static_cast<Field>(0.018203) * t3) * arcsecond};
}

/// Mean equator of date from the mean equator of J2000.
template <std::floating_point Field>
Vector3<Field> apply_precession(
  const Vector3<Field>& vector,
  const PrecessionAngles<Field>& angles)
{
  return rotate_z(
    rotate_y(rotate_z(vector, -angles.zeta), angles.theta),
    -angles.z);
}

/// Inverse of apply_precession.
template <std::floating_point Field>
Vector3<Field> inverse_precession(
  const Vector3<Field>& vector,
  const PrecessionAngles<Field>& angles)
{
  return rotate_z(
    rotate_y(rotate_z(vector, angles.z), -angles.theta),
    angles.zeta);
}

/// Nutation for the first terms of the IAU 1980 series.
///
/// terms must lie in 0..=106. Corrections are radians added after the sum.
/// The equation of the equinoxes is delta psi times cos of the true obliquity.
/// The 0.00264 arcsecond terms in the lunar node are omitted.
template <std::floating_point Field>
NutationAngles<Field> nutation_angles(
  const Field julian_centuries,
  const int terms,
  const Field delta_psi_correction,
  const Field delta_epsilon_correction)
{
  if (terms < 0 || terms > iau1980_term_count)
  {
    throw std::invalid_argument("nutation term count is outside 0..=106");
  }
  const detail::FundamentalArguments<Field> arguments {
    detail::fundamental_arguments(julian_centuries)};
  Field delta_psi {0};
  Field delta_epsilon {0};
  for (int index {0}; index < terms; ++index)
  {
    const detail::Iau1980Term& term {detail::kIau1980Terms[index]};
    const Field argument {
      static_cast<Field>(term.multipliers[0]) * arguments.moon_anomaly
      + static_cast<Field>(term.multipliers[1]) * arguments.sun_anomaly
      + static_cast<Field>(term.multipliers[2]) * arguments.moon_latitude
      + static_cast<Field>(term.multipliers[3]) * arguments.sun_elongation
      + static_cast<Field>(term.multipliers[4]) * arguments.moon_node};
    delta_psi += (static_cast<Field>(term.sine)
      + static_cast<Field>(term.sine_rate) * julian_centuries) * std::sin(argument);
    delta_epsilon += (static_cast<Field>(term.cosine)
      + static_cast<Field>(term.cosine_rate) * julian_centuries) * std::cos(argument);
  }
  const Field scale {
    std::numbers::pi_v<Field>
    / (static_cast<Field>(180) * static_cast<Field>(3600) * static_cast<Field>(10000))};
  delta_psi = delta_psi * scale + delta_psi_correction;
  delta_epsilon = delta_epsilon * scale + delta_epsilon_correction;
  const Field mean {detail::mean_obliquity(julian_centuries)};
  const Field obliquity {mean + delta_epsilon};
  return NutationAngles<Field>{
    delta_psi,
    delta_epsilon,
    mean,
    obliquity,
    delta_psi * std::cos(obliquity)};
}

/// True equator of date from the mean equator of date.
/// Uses mean_obliquity, delta_psi, and obliquity as given.
template <std::floating_point Field>
Vector3<Field> apply_nutation(
  const Vector3<Field>& vector,
  const NutationAngles<Field>& angles)
{
  return rotate_x(
    rotate_z(rotate_x(vector, angles.mean_obliquity), -angles.delta_psi),
    -angles.obliquity);
}

/// Inverse of apply_nutation.
template <std::floating_point Field>
Vector3<Field> inverse_nutation(
  const Vector3<Field>& vector,
  const NutationAngles<Field>& angles)
{
  return rotate_x(
    rotate_z(rotate_x(vector, angles.obliquity), angles.delta_psi),
    -angles.mean_obliquity);
}

/// Greenwich mean sidereal angle, radians. Delegates to the existing series.
template <std::floating_point Field>
Field greenwich_mean_sidereal_angle(const Field julian_centuries_ut1)
{
  return SatelliteModels::greenwich_mean_sidereal_time(julian_centuries_ut1);
}

/// GMST plus the equation of the equinoxes.
template <std::floating_point Field>
Field apparent_sidereal_angle(
  const Field julian_centuries_ut1,
  const Field equation_of_equinoxes)
{
  return SatelliteModels::greenwich_mean_sidereal_time(julian_centuries_ut1)
    + equation_of_equinoxes;
}

/// Nominal Earth rate times (1 - LOD/86400).
template <std::floating_point Field>
Field earth_rotation_rate(const Field length_of_day_seconds, const Field nominal_rate)
{
  return nominal_rate * (
    static_cast<Field>(1) - length_of_day_seconds / static_cast<Field>(86400));
}

/// R2(-x_p) R1(-y_p). The s' locator is omitted.
template <std::floating_point Field>
Vector3<Field> apply_polar_motion(
  const Vector3<Field>& vector,
  const Field polar_x,
  const Field polar_y)
{
  return rotate_y(rotate_x(vector, -polar_y), -polar_x);
}

/// Inverse of apply_polar_motion.
template <std::floating_point Field>
Vector3<Field> inverse_polar_motion(
  const Vector3<Field>& vector,
  const Field polar_x,
  const Field polar_y)
{
  return rotate_x(rotate_y(vector, polar_x), polar_y);
}

/// Pseudo-Earth-fixed state from the true equator of date.
/// v_P = R3(theta) v_T - omega z-hat cross r_P.
template <std::floating_point Field>
CartesianState<Field> tod_to_pseudo_earth_fixed(
  const CartesianState<Field>& state,
  const Field sidereal_angle,
  const Field rotation_rate)
{
  const Vector3<Field> position {rotate_z(state.position, sidereal_angle)};
  const Vector3<Field> rotated_velocity {rotate_z(state.velocity, sidereal_angle)};
  const Vector3<Field> omega {
    static_cast<Field>(0),
    static_cast<Field>(0),
    rotation_rate};
  return CartesianState<Field>{
    position,
    rotated_velocity - detail::cross(omega, position)};
}

/// True equator of date from the pseudo-Earth-fixed state.
template <std::floating_point Field>
CartesianState<Field> pseudo_earth_fixed_to_tod(
  const CartesianState<Field>& state,
  const Field sidereal_angle,
  const Field rotation_rate)
{
  const Vector3<Field> omega {
    static_cast<Field>(0),
    static_cast<Field>(0),
    rotation_rate};
  const Vector3<Field> inertial_in_rotating {
    state.velocity + detail::cross(omega, state.position)};
  return CartesianState<Field>{
    rotate_z(state.position, -sidereal_angle),
    rotate_z(inertial_in_rotating, -sidereal_angle)};
}

namespace detail
{

template <std::floating_point Field>
struct OrientedRotation
{
  PrecessionAngles<Field> precession;
  NutationAngles<Field> nutation;
  Field sidereal_angle;
  Field rotation_rate;
};

template <std::floating_point Field>
OrientedRotation<Field> oriented_rotation(const EarthOrientation<Field>& orientation)
{
  OrientedRotation<Field> rotation {};
  rotation.precession = precession_angles(orientation.julian_centuries_tt);
  rotation.nutation = nutation_angles(
    orientation.julian_centuries_tt,
    orientation.nutation_terms,
    orientation.delta_psi_correction,
    orientation.delta_epsilon_correction);
  rotation.sidereal_angle = apparent_sidereal_angle(
    orientation.julian_centuries_ut1,
    rotation.nutation.equation_of_equinoxes);
  rotation.rotation_rate = earth_rotation_rate(
    orientation.length_of_day_seconds,
    orientation.nominal_rotation_rate);
  return rotation;
}

template <std::floating_point Field>
CartesianState<Field> to_true_of_date(
  const CartesianState<Field>& state,
  const PrecessionAngles<Field>& precession,
  const NutationAngles<Field>& nutation)
{
  return CartesianState<Field>{
    apply_nutation(apply_precession(state.position, precession), nutation),
    apply_nutation(apply_precession(state.velocity, precession), nutation)};
}

template <std::floating_point Field>
CartesianState<Field> from_true_of_date(
  const CartesianState<Field>& state,
  const PrecessionAngles<Field>& precession,
  const NutationAngles<Field>& nutation)
{
  return CartesianState<Field>{
    inverse_precession(inverse_nutation(state.position, nutation), precession),
    inverse_precession(inverse_nutation(state.velocity, nutation), precession)};
}

template <std::floating_point Field>
Vector3<Field> gcrf_map(
  const Vector3<Field>& vector,
  const PrecessionAngles<Field>& precession,
  const NutationAngles<Field>& series,
  const NutationAngles<Field>& corrected)
{
  const Vector3<Field> mean {apply_precession(vector, precession)};
  const Vector3<Field> tod {apply_nutation(mean, series)};
  const Vector3<Field> corrected_mean {inverse_nutation(tod, corrected)};
  return inverse_precession(corrected_mean, precession);
}

template <std::floating_point Field>
Vector3<Field> gcrf_inverse_map(
  const Vector3<Field>& vector,
  const PrecessionAngles<Field>& precession,
  const NutationAngles<Field>& series,
  const NutationAngles<Field>& corrected)
{
  const Vector3<Field> mean {apply_precession(vector, precession)};
  const Vector3<Field> tod {apply_nutation(mean, corrected)};
  const Vector3<Field> series_mean {inverse_nutation(tod, series)};
  return inverse_precession(series_mean, precession);
}

template <std::floating_point Field>
Field ellipsoid_eccentricity_squared(
  const Field equatorial_radius,
  const Field flattening)
{
  if (!(equatorial_radius > static_cast<Field>(0))
      || !(flattening >= static_cast<Field>(0))
      || !(flattening < static_cast<Field>(1)))
  {
    throw std::invalid_argument("ellipsoid radius or flattening");
  }
  return flattening * (static_cast<Field>(2) - flattening);
}

} // namespace detail

/// J2000 to the pseudo-Earth-fixed frame, before polar motion.
template <std::floating_point Field>
CartesianState<Field> j2000_to_pseudo_earth_fixed(
  const CartesianState<Field>& state,
  const EarthOrientation<Field>& orientation)
{
  const detail::OrientedRotation<Field> rotation {detail::oriented_rotation(orientation)};
  const CartesianState<Field> tod {
    detail::to_true_of_date(state, rotation.precession, rotation.nutation)};
  return tod_to_pseudo_earth_fixed(tod, rotation.sidereal_angle, rotation.rotation_rate);
}

/// Pseudo-Earth-fixed frame back to J2000.
template <std::floating_point Field>
CartesianState<Field> pseudo_earth_fixed_to_j2000(
  const CartesianState<Field>& state,
  const EarthOrientation<Field>& orientation)
{
  const detail::OrientedRotation<Field> rotation {detail::oriented_rotation(orientation)};
  const CartesianState<Field> tod {
    pseudo_earth_fixed_to_tod(state, rotation.sidereal_angle, rotation.rotation_rate)};
  return detail::from_true_of_date(tod, rotation.precession, rotation.nutation);
}

/// J2000 to ITRF. Polar motion rotates the pseudo-Earth-fixed state.
template <std::floating_point Field>
CartesianState<Field> j2000_to_itrf(
  const CartesianState<Field>& state,
  const EarthOrientation<Field>& orientation)
{
  const CartesianState<Field> pef {j2000_to_pseudo_earth_fixed(state, orientation)};
  return CartesianState<Field>{
    apply_polar_motion(pef.position, orientation.polar_motion_x, orientation.polar_motion_y),
    apply_polar_motion(pef.velocity, orientation.polar_motion_x, orientation.polar_motion_y)};
}

/// ITRF back to J2000.
template <std::floating_point Field>
CartesianState<Field> itrf_to_j2000(
  const CartesianState<Field>& state,
  const EarthOrientation<Field>& orientation)
{
  const CartesianState<Field> pef {
    inverse_polar_motion(state.position, orientation.polar_motion_x, orientation.polar_motion_y),
    inverse_polar_motion(state.velocity, orientation.polar_motion_x, orientation.polar_motion_y)};
  return pseudo_earth_fixed_to_j2000(pef, orientation);
}

/// J2000 to TEME. Both frames are treated as inertial, so velocity is rotated
/// and the transport term is not applied.
template <std::floating_point Field>
CartesianState<Field> j2000_to_teme(
  const CartesianState<Field>& state,
  const EarthOrientation<Field>& orientation)
{
  const detail::OrientedRotation<Field> rotation {detail::oriented_rotation(orientation)};
  const CartesianState<Field> tod {
    detail::to_true_of_date(state, rotation.precession, rotation.nutation)};
  return CartesianState<Field>{
    rotate_z(tod.position, rotation.nutation.equation_of_equinoxes),
    rotate_z(tod.velocity, rotation.nutation.equation_of_equinoxes)};
}

/// TEME back to J2000.
template <std::floating_point Field>
CartesianState<Field> teme_to_j2000(
  const CartesianState<Field>& state,
  const EarthOrientation<Field>& orientation)
{
  const detail::OrientedRotation<Field> rotation {detail::oriented_rotation(orientation)};
  const CartesianState<Field> tod {
    rotate_z(state.position, -rotation.nutation.equation_of_equinoxes),
    rotate_z(state.velocity, -rotation.nutation.equation_of_equinoxes)};
  return detail::from_true_of_date(tod, rotation.precession, rotation.nutation);
}

/// J2000 to the nutation-corrected frame called GCRF by the later library.
///
/// This applies Earth-orientation corrections on top of IAU 1980. It is not
/// the IAU 2000/2006 frame bias. Zero corrections leave the state unchanged.
template <std::floating_point Field>
CartesianState<Field> j2000_to_gcrf(
  const CartesianState<Field>& state,
  const EarthOrientation<Field>& orientation)
{
  const PrecessionAngles<Field> precession {
    precession_angles(orientation.julian_centuries_tt)};
  const NutationAngles<Field> series {nutation_angles(
    orientation.julian_centuries_tt,
    orientation.nutation_terms,
    static_cast<Field>(0),
    static_cast<Field>(0))};
  const NutationAngles<Field> corrected {nutation_angles(
    orientation.julian_centuries_tt,
    orientation.nutation_terms,
    orientation.delta_psi_correction,
    orientation.delta_epsilon_correction)};
  return CartesianState<Field>{
    detail::gcrf_map(state.position, precession, series, corrected),
    detail::gcrf_map(state.velocity, precession, series, corrected)};
}

/// Inverse of j2000_to_gcrf.
template <std::floating_point Field>
CartesianState<Field> gcrf_to_j2000(
  const CartesianState<Field>& state,
  const EarthOrientation<Field>& orientation)
{
  const PrecessionAngles<Field> precession {
    precession_angles(orientation.julian_centuries_tt)};
  const NutationAngles<Field> series {nutation_angles(
    orientation.julian_centuries_tt,
    orientation.nutation_terms,
    static_cast<Field>(0),
    static_cast<Field>(0))};
  const NutationAngles<Field> corrected {nutation_angles(
    orientation.julian_centuries_tt,
    orientation.nutation_terms,
    orientation.delta_psi_correction,
    orientation.delta_epsilon_correction)};
  return CartesianState<Field>{
    detail::gcrf_inverse_map(state.position, precession, series, corrected),
    detail::gcrf_inverse_map(state.velocity, precession, series, corrected)};
}

/// Rectangular coordinates from geodetic latitude, longitude, and height.
///
/// equatorial_radius and height share a length unit. The forward map uses
/// the prime vertical radius.
template <std::floating_point Field>
Vector3<Field> geodetic_to_rectangular(
  const GeodeticPosition<Field>& geodetic,
  const Field equatorial_radius,
  const Field flattening)
{
  const Field eccentricity_squared {
    detail::ellipsoid_eccentricity_squared(equatorial_radius, flattening)};
  if (!std::isfinite(geodetic.latitude) || !std::isfinite(geodetic.longitude)
      || !std::isfinite(geodetic.height))
  {
    throw std::invalid_argument("geodetic position is not finite");
  }
  const Field sine {std::sin(geodetic.latitude)};
  const Field cosine {std::cos(geodetic.latitude)};
  const Field prime_vertical {
    equatorial_radius / std::sqrt(static_cast<Field>(1) - eccentricity_squared * sine * sine)};
  const Field radial {prime_vertical + geodetic.height};
  return Vector3<Field>{
    radial * cosine * std::cos(geodetic.longitude),
    radial * cosine * std::sin(geodetic.longitude),
    (prime_vertical * (static_cast<Field>(1) - eccentricity_squared) + geodetic.height) * sine};
}

/// Geodetic latitude, longitude, and height from rectangular coordinates.
///
/// The latitude iteration is singular where the cylindrical radius is zero.
template <std::floating_point Field>
GeodeticPosition<Field> rectangular_to_geodetic(
  const Vector3<Field>& position,
  const Field equatorial_radius,
  const Field flattening)
{
  const Field eccentricity_squared {
    detail::ellipsoid_eccentricity_squared(equatorial_radius, flattening)};
  if (!std::isfinite(position.x()) || !std::isfinite(position.y())
      || !std::isfinite(position.z()))
  {
    throw std::invalid_argument("geodetic position is not finite");
  }
  const Field cylindrical {std::hypot(position.x(), position.y())};
  if (!(cylindrical > static_cast<Field>(0)))
  {
    throw std::invalid_argument("geodetic pole is singular");
  }
  const Field longitude {std::atan2(position.y(), position.x())};
  Field latitude {std::atan2(position.z(), cylindrical)};
  for (int iteration {0}; iteration < 30; ++iteration)
  {
    const Field sine {std::sin(latitude)};
    const Field prime_vertical {
      equatorial_radius / std::sqrt(static_cast<Field>(1) - eccentricity_squared * sine * sine)};
    const Field next {std::atan2(
      position.z() + prime_vertical * eccentricity_squared * sine,
      cylindrical)};
    const Field change {std::abs(next - latitude)};
    latitude = next;
    if (change < static_cast<Field>(1e-15))
    {
      break;
    }
  }
  const Field sine {std::sin(latitude)};
  const Field cosine {std::cos(latitude)};
  const Field prime_vertical {
    equatorial_radius / std::sqrt(static_cast<Field>(1) - eccentricity_squared * sine * sine)};
  const Field height {std::abs(cosine) >= std::abs(sine)
    ? cylindrical / cosine - prime_vertical
    : position.z() / sine
      - prime_vertical * (static_cast<Field>(1) - eccentricity_squared)};
  return GeodeticPosition<Field>{latitude, longitude, height};
}

} // namespace Frames
} // namespace Astrodynamics

#endif
