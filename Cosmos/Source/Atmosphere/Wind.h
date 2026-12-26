//------------------------------------------------------------------------------
/// \file Wind.h
/// \brief Mean wind against altitude, the one-minus-cosine gust, and Dryden
///   turbulence with an exact step of any length.
///
/// Derivation: documents/derivations/WindAndFlightCondition.md, sections 3 to
/// 5. Section and equation numbers below are the note's unless a document is
/// named: G08 is NASA/TM-2008-215633, DSNE is SLS-SPEC-159 revision I.
///
/// Local axes are east, north, up. A wind is named by the direction it comes
/// from, clockwise from north. The filter of the turbulence knows no planet:
/// only the profiles and EarthTurbulence belong to one.
///
/// Rust twin: cosmos_atmosphere::wind.
//------------------------------------------------------------------------------
#ifndef ATMOSPHERE_WIND_H
#define ATMOSPHERE_WIND_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Planet.h"
#include "Numerical/Interpolation/FixedTable.h"
#include "Numerical/Random/Philox.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

namespace Atmosphere
{

/// The most altitudes a table of wind or turbulence holds.
inline constexpr int maximum_wind_altitudes {32};
/// von Karman's constant as G08 Eq. (2.119) takes it.
inline constexpr double von_karman_constant {0.4};
/// 60 ft in m, the height NASA refers ground winds to.
inline constexpr double reference_wind_height {18.3};
/// The least peak wind, m/s, for which NASA states the gust factor of
/// KennedySurfaceWind (G08 p. 2-23). Below 2.15 m/s its exponent is negative.
inline constexpr double least_kennedy_peak_wind {4.0};
/// The design peak wind at 18.3 m for a launch at Kennedy Space Center, m/s
/// (DSNE pp. 59, 60).
inline constexpr double kennedy_launch_peak_wind {17.7};
/// Up to this height above the ground the surface layer gives the wind, m. NASA
/// means Florida (G08 p. 2-138); an estimate elsewhere.
inline constexpr double surface_layer_top {150.0};
/// From surface_layer_top to this height the wind is constant, m.
inline constexpr double constant_wind_top {300.0};
/// 1000 ft in m: below it the ground governs the turbulence.
inline constexpr double boundary_layer_top {304.8};
/// Phi^-1(0.995): a normal number exceeds it in magnitude with probability one
/// percent.
inline constexpr double one_percent_risk_quantile {2.5758293035489004};

namespace Details
{

/// The three standard deviations at 18.3 m over the friction velocity, along
/// the mean wind, across it and up: G08 Eqs. (2.116) to (2.118).
inline constexpr double surface_deviation_along {2.5};
inline constexpr double surface_deviation_across {1.91};
inline constexpr double surface_deviation_up {1.41};
/// The three scale lengths at 18.3 m, m: G08 Eq. (2.115).
inline constexpr double surface_scale_along {31.5};
inline constexpr double surface_scale_across {18.4};
inline constexpr double surface_scale_up {10.0};
/// The scale length of every component at 304.8 m, m: G08 p. 2-111.
inline constexpr double boundary_layer_top_scale {190.0};

template <std::floating_point Field>
bool is_positive_and_finite(const Field value)
{
  return value > static_cast<Field>(0) && std::isfinite(value);
}

template <std::floating_point Field>
bool is_a_direction(const Field value)
{
  const Field turn {static_cast<Field>(2) * std::numbers::pi_v<Field>};
  return value >= -turn && value <= turn;
}

} // namespace Details

//------------------------------------------------------------------------------
// Mean wind, section 3.
//------------------------------------------------------------------------------

/// A horizontal wind: its speed, m/s, and the direction it comes from,
/// clockwise from north, rad.
template <std::floating_point Field = double>
struct HorizontalWind
{
  Field speed;
  Field direction;

  /// From the components toward the east and toward the north. A calm gets the
  /// direction 0, whatever the signs of its zeros.
  COSMOS_HOST_DEVICE static HorizontalWind from_velocity(
    const Field east,
    const Field north)
  {
    const Field zero {static_cast<Field>(0)};
    const Field speed {std::sqrt(east * east + north * north)};
    return HorizontalWind {
      speed, speed == zero ? zero : std::atan2(-east, -north)};
  }

  /// The velocity of the air: east, north, up.
  COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> velocity() const
  {
    return Algebra::FixedSize::Vector3<Field> {{
      -speed * std::sin(direction),
      -speed * std::cos(direction),
      static_cast<Field>(0)}};
  }
};

/// Local components (east, north, up) to those of the frame that the position
/// was given in.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> local_to_inertial(
  const GeodeticPosition<Field>& geodetic,
  const Algebra::FixedSize::Vector3<Field>& local)
{
  return Algebra::FixedSize::transpose_vector_product(
    east_north_up(geodetic), local);
}

/// Rows are the unit vectors along the wind, across it (up cross along) and up,
/// in east-north-up components, so the matrix takes local components to these.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Matrix3<Field> wind_axes(
  const Field direction)
{
  using Algebra::FixedSize::Vector3;
  const Field zero {static_cast<Field>(0)};
  const Field sine {std::sin(direction)};
  const Field cosine {std::cos(direction)};
  return Algebra::FixedSize::Matrix3<Field> {{
    Vector3<Field> {{-sine, -cosine, zero}},
    Vector3<Field> {{cosine, -sine, zero}},
    Vector3<Field> {{zero, zero, static_cast<Field>(1)}}}};
}

/// U = (u* / kappa) ln(z / z0), zero below z0: strong wind over flat ground of
/// one roughness.
template <std::floating_point Field = double>
struct LogarithmicSurfaceLayer
{
  Field velocity_scale_;  // u* / kappa, m/s
  Field roughness_length_;  // m

  /// \param reference_speed the mean wind at reference_height, m/s.
  /// \throws std::invalid_argument for a speed that is negative or not finite,
  ///   or heights that do not satisfy 0 < z0 < z_r.
  static LogarithmicSurfaceLayer create(
    const Field reference_speed,
    const Field reference_height,
    const Field roughness_length)
  {
    if (!(reference_speed >= static_cast<Field>(0)) ||
      !std::isfinite(reference_speed))
    {
      throw std::invalid_argument("reference wind speed negative");
    }
    if (!Details::is_positive_and_finite(roughness_length) ||
      !(reference_height > roughness_length) ||
      !std::isfinite(reference_height))
    {
      throw std::invalid_argument("roughness length not in (0, z_r)");
    }
    return LogarithmicSurfaceLayer {
      reference_speed / std::log(reference_height / roughness_length),
      roughness_length};
  }

  /// \param height above the ground, m.
  COSMOS_HOST_DEVICE Field mean_speed(const Field height) const
  {
    if (height <= roughness_length_)
    {
      return static_cast<Field>(0);
    }
    return velocity_scale_ * std::log(height / roughness_length_);
  }

  /// u* = kappa U_r / ln(z_r / z0), m/s.
  COSMOS_HOST_DEVICE Field friction_velocity() const
  {
    return static_cast<Field>(von_karman_constant) * velocity_scale_;
  }
};

/// NASA's ground wind at Kennedy Space Center, from the peak wind at 18.3 m:
/// the profile of the peak, and the mean over ten minutes that goes with it.
/// DSNE pp. 56, 57; G08 Eqs. (2.1), (2.2), (2.16) to (2.18). Tabulated there
/// from 10 to 270 m.
template <std::floating_point Field = double>
struct KennedySurfaceWind
{
  Field reference_peak_speed_;
  // k of the peak profile, p and g0 of the gust factor.
  Field peak_exponent_;
  Field gust_exponent_;
  Field gust_divisor_;

  /// \param reference_peak_speed at 18.3 m, m/s.
  /// \throws std::invalid_argument below least_kennedy_peak_wind.
  static KennedySurfaceWind create(const Field reference_peak_speed)
  {
    if (!(reference_peak_speed >=
        static_cast<Field>(least_kennedy_peak_wind)) ||
      !std::isfinite(reference_peak_speed))
    {
      throw std::invalid_argument("peak wind below the range of the gust law");
    }
    const Field decay {
      std::exp(static_cast<Field>(-0.2) * reference_peak_speed)};
    return KennedySurfaceWind {
      reference_peak_speed,
      static_cast<Field>(1.6) *
        std::pow(reference_peak_speed, static_cast<Field>(-0.75)),
      static_cast<Field>(0.283) - static_cast<Field>(0.435) * decay,
      static_cast<Field>(1.98) - static_cast<Field>(1.887) * decay};
  }

  /// \param height above the ground, m. Zero on it and below.
  COSMOS_HOST_DEVICE Field peak_speed(const Field height) const
  {
    if (height <= static_cast<Field>(0))
    {
      return static_cast<Field>(0);
    }
    return reference_peak_speed_ * std::pow(
      height / static_cast<Field>(reference_wind_height), peak_exponent_);
  }

  /// Peak over mean, for height > 0.
  COSMOS_HOST_DEVICE Field gust_factor(const Field height) const
  {
    return static_cast<Field>(1) + std::pow(
      static_cast<Field>(reference_wind_height) / height, gust_exponent_) /
        gust_divisor_;
  }

  /// The wind that turbulence is added to; the peak contains it already.
  COSMOS_HOST_DEVICE Field mean_speed(const Field height) const
  {
    if (height <= static_cast<Field>(0))
    {
      return static_cast<Field>(0);
    }
    return peak_speed(height) / gust_factor(height);
  }
};

enum class SurfaceLayerKind : std::int32_t
{
  Logarithmic,
  Kennedy
};

/// One of the two laws. A tagged pair and not std::variant, which has no device
/// version; the law that is not meant stays zero and is not read.
template <std::floating_point Field = double>
struct SurfaceLayer
{
  SurfaceLayerKind kind;
  LogarithmicSurfaceLayer<Field> logarithmic;
  KennedySurfaceWind<Field> kennedy;

  COSMOS_HOST_DEVICE static SurfaceLayer from(
    const LogarithmicSurfaceLayer<Field>& law)
  {
    SurfaceLayer layer {};
    layer.kind = SurfaceLayerKind::Logarithmic;
    layer.logarithmic = law;
    return layer;
  }

  COSMOS_HOST_DEVICE static SurfaceLayer from(
    const KennedySurfaceWind<Field>& law)
  {
    SurfaceLayer layer {};
    layer.kind = SurfaceLayerKind::Kennedy;
    layer.kennedy = law;
    return layer;
  }

  /// \param height above the ground, m.
  COSMOS_HOST_DEVICE Field mean_speed(const Field height) const
  {
    return kind == SurfaceLayerKind::Kennedy ?
      kennedy.mean_speed(height) : logarithmic.mean_speed(height);
  }
};

/// Wind speed and direction at increasing altitudes, linear between them and
/// constant beyond them, over an optional surface layer (sections 3.2, 3.5).
template <std::floating_point Field = double>
struct WindProfile
{
  using Table =
    Numerical::Interpolation::FixedTable<Field, maximum_wind_altitudes>;

  Table speeds_;
  // Continued from entry to entry the short way round, so not within one turn.
  Table directions_;
  bool has_surface_layer_;
  Field ground_altitude_;
  SurfaceLayer<Field> surface_layer_;

  /// \param altitudes strictly increasing, m, 1 to 32 of them.
  /// \param speeds m/s.
  /// \param directions the wind comes from, clockwise from north, rad, each
  ///   within one turn of zero. More is an angle in degrees.
  /// \throws std::invalid_argument for anything else.
  static WindProfile create(
    const std::span<const Field> altitudes,
    const std::span<const Field> speeds,
    const std::span<const Field> directions)
  {
    if (speeds.size() != altitudes.size() ||
      directions.size() != altitudes.size())
    {
      throw std::invalid_argument("not one wind for each altitude");
    }
    const Field turn {static_cast<Field>(2) * std::numbers::pi_v<Field>};
    std::vector<Field> continued;
    continued.reserve(directions.size());
    for (std::size_t i {0}; i < directions.size(); ++i)
    {
      if (!(speeds[i] >= static_cast<Field>(0)) || !std::isfinite(speeds[i]))
      {
        throw std::invalid_argument("wind speed negative");
      }
      if (!Details::is_a_direction(directions[i]))
      {
        throw std::invalid_argument("wind direction beyond one turn");
      }
      if (i == 0)
      {
        continued.push_back(directions[i]);
        continue;
      }
      const Field change {directions[i] - directions[i - 1]};
      continued.push_back(continued[i - 1] + (change - turn *
        std::floor(change / turn + static_cast<Field>(0.5))));
    }
    const std::vector<Field> knots {altitudes.begin(), altitudes.end()};
    WindProfile profile {};
    // The table refuses a wrong number of altitudes and a wrong order.
    profile.speeds_ = Table::from_knots(
      knots, std::vector<Field> {speeds.begin(), speeds.end()});
    profile.directions_ = Table::from_knots(knots, continued);
    return profile;
  }

  /// From components toward the east and the north, m/s. Speed and direction
  /// are interpolated, not the components.
  static WindProfile from_velocities(
    const std::span<const Field> altitudes,
    const std::span<const Field> east,
    const std::span<const Field> north)
  {
    if (east.size() != altitudes.size() || north.size() != altitudes.size())
    {
      throw std::invalid_argument("not one wind for each altitude");
    }
    std::vector<Field> speeds;
    std::vector<Field> directions;
    for (std::size_t i {0}; i < east.size(); ++i)
    {
      const HorizontalWind<Field> wind {
        HorizontalWind<Field>::from_velocity(east[i], north[i])};
      speeds.push_back(wind.speed);
      directions.push_back(wind.direction);
    }
    return create(altitudes, speeds, directions);
  }

  /// The profile with the wind near the ground: the surface layer to 150 m
  /// above it, constant to 300 m, then linear to the first altitude of the
  /// table. The direction there is that of the first altitude.
  ///
  /// \throws std::invalid_argument unless the ground is finite and its 300 m
  ///   lie under the first altitude.
  WindProfile with_surface_layer(
    const Field ground_altitude,
    const SurfaceLayer<Field>& layer) const
  {
    const Field height_of_table {speeds_.abscissae[0] - ground_altitude};
    if (!(height_of_table > static_cast<Field>(constant_wind_top)) ||
      !std::isfinite(height_of_table))
    {
      throw std::invalid_argument("no room for the surface layer");
    }
    WindProfile profile {*this};
    profile.has_surface_layer_ = true;
    profile.ground_altitude_ = ground_altitude;
    profile.surface_layer_ = layer;
    return profile;
  }

  /// \param altitude above the ellipsoid, m. One that is not a number gives a
  ///   wind that is not.
  COSMOS_HOST_DEVICE HorizontalWind<Field> wind_at(const Field altitude) const
  {
    const Field direction {directions_.value(altitude)};
    const Field first_altitude {speeds_.abscissae[0]};
    if (!has_surface_layer_ || !(altitude < first_altitude))
    {
      return HorizontalWind<Field> {speeds_.value(altitude), direction};
    }
    const Field held {static_cast<Field>(surface_layer_top)};
    const Field joint {static_cast<Field>(constant_wind_top)};
    const Field height {altitude - ground_altitude_};
    if (height <= held)
    {
      return HorizontalWind<Field> {
        surface_layer_.mean_speed(height), direction};
    }
    const Field speed {surface_layer_.mean_speed(held)};
    if (height <= joint)
    {
      return HorizontalWind<Field> {speed, direction};
    }
    return HorizontalWind<Field> {
      speed + (speeds_.ordinates[0] - speed) * ((height - joint) /
        (first_altitude - ground_altitude_ - joint)),
      direction};
  }

  /// Above it the wind is held, which is a guess, m.
  COSMOS_HOST_DEVICE Field last_altitude() const
  {
    return speeds_.abscissae[speeds_.count - 1];
  }
};

/// The part of the time the wind stays under the envelope, in the windiest
/// month at each altitude, percent.
enum class WindPercentile : std::int32_t
{
  Fifty,
  SeventyFive,
  Ninety,
  NinetyFive,
  NinetyNine
};

/// The envelope of scalar wind speed over Kennedy Space Center, G08 Table 2-72,
/// p. 2-123: over all months and altitudes at once, so no day has all of it.
/// NASA gives no direction.
template <std::floating_point Field = double>
WindProfile<Field> kennedy_wind_envelope(
  const WindPercentile percentile,
  const Field direction)
{
  constexpr std::size_t rows {13};
  constexpr double kilometres[rows] {
    1.0, 6.0, 11.0, 12.0, 13.0, 20.0, 23.0, 40.0, 50.0, 58.0, 60.0, 75.0, 80.0};
  constexpr double speeds[5][rows] {
    {8.0, 23.0, 43.0, 45.0, 43.0, 7.0, 7.0, 43.0, 75.0, 85.0, 85.0, 15.0, 15.0},
    {13.0, 31.0, 55.0, 57.0, 56.0, 12.0, 12.0, 57.0, 83.0, 96.0, 96.0, 22.0,
      22.0},
    {16.0, 39.0, 66.0, 68.0, 67.0, 17.0, 17.0, 70.0, 91.0, 106.0, 106.0, 28.0,
      28.0},
    {19.0, 44.0, 73.0, 75.0, 74.0, 20.0, 20.0, 78.0, 95.0, 112.0, 112.0, 30.0,
      30.0},
    {24.0, 52.0, 88.0, 92.0, 86.0, 25.0, 25.0, 88.0, 104.0, 123.0, 123.0, 37.0,
      37.0}};
  const auto column {static_cast<std::size_t>(percentile)};
  if (column >= 5)
  {
    throw std::invalid_argument("not a percentile of the table");
  }
  std::vector<Field> altitudes;
  std::vector<Field> speed_column;
  for (std::size_t i {0}; i < rows; ++i)
  {
    altitudes.push_back(static_cast<Field>(1000.0 * kilometres[i]));
    speed_column.push_back(static_cast<Field>(speeds[column][i]));
  }
  return WindProfile<Field>::create(
    altitudes, speed_column, std::vector<Field>(rows, direction));
}

/// The same with the mean wind that goes with NASA's limit for a launch near
/// the ground.
template <std::floating_point Field = double>
WindProfile<Field> kennedy_launch_wind(
  const WindPercentile percentile,
  const Field direction,
  const Field ground_altitude)
{
  return kennedy_wind_envelope(percentile, direction).with_surface_layer(
    ground_altitude,
    SurfaceLayer<Field>::from(KennedySurfaceWind<Field>::create(
      static_cast<Field>(kennedy_launch_peak_wind))));
}

/// The mean wind of the reference run of Mars-GRAM 2010 near Viking 1,
/// NASA/TM-2014-217499, Appendix C, pp. 40 to 46: one output of a model and not
/// a percentile, so an example of the size and not a design case. Altitudes are
/// above the MOLA areoid; the ground there is at -3.6 km.
template <std::floating_point Field = double>
WindProfile<Field> mars_gram_2010_wind()
{
  constexpr std::size_t rows {19};
  constexpr double east[rows] {
    2.8, 2.5, -16.4, -19.7, -30.6, -42.1, -60.3, -84.4, -89.0, -86.7, -86.4,
    -68.2, -45.7, -29.4, -48.9, -47.9, -10.7, 7.9, 8.6};
  constexpr double north[rows] {
    -7.9, 3.0, 9.5, 10.8, 8.2, 9.5, -4.5, -14.5, -9.0, -12.8, 12.2, -1.9, -12.5,
    -23.0, -39.0, -19.0, -10.3, -7.9, -12.5};
  std::vector<Field> altitudes;
  std::vector<Field> toward_east;
  std::vector<Field> toward_north;
  for (std::size_t i {0}; i < rows; ++i)
  {
    altitudes.push_back(static_cast<Field>(5000.0 * static_cast<double>(i)));
    toward_east.push_back(static_cast<Field>(east[i]));
    toward_north.push_back(static_cast<Field>(north[i]));
  }
  return WindProfile<Field>::from_velocities(
    altitudes, toward_east, toward_north);
}

//------------------------------------------------------------------------------
// The discrete gust, section 4.
//------------------------------------------------------------------------------

/// A gust that rises over edge_length as (1 - cos) / 2, stays, and falls the
/// same way. With no plateau it is the one-minus-cosine gust.
template <std::floating_point Field = double>
struct OneMinusCosineGust
{
  Field amplitude_;  // m/s
  Field start_;      // m, as are the two lengths
  Field edge_length_;
  Field plateau_length_;

  /// \param amplitude m/s, not negative: the direction is the caller's.
  /// \param start where the gust begins, m, along the path or in altitude.
  /// \throws std::invalid_argument unless edge_length > 0, plateau_length >= 0
  ///   and all are finite.
  static OneMinusCosineGust create(
    const Field amplitude,
    const Field start,
    const Field edge_length,
    const Field plateau_length)
  {
    if (!(amplitude >= static_cast<Field>(0)) || !std::isfinite(amplitude))
    {
      throw std::invalid_argument("gust amplitude negative");
    }
    if (!std::isfinite(start) ||
      !Details::is_positive_and_finite(edge_length) ||
      !(plateau_length >= static_cast<Field>(0)) ||
      !std::isfinite(plateau_length))
    {
      throw std::invalid_argument("gust length out of range");
    }
    return OneMinusCosineGust {amplitude, start, edge_length, plateau_length};
  }

  /// m/s at a position on the scale of start, m.
  COSMOS_HOST_DEVICE Field speed(const Field position) const
  {
    const Field distance {position - start_};
    const Field to_end {length() - distance};
    const Field from_nearer_end {to_end < distance ? to_end : distance};
    if (from_nearer_end <= static_cast<Field>(0))
    {
      return static_cast<Field>(0);
    }
    if (from_nearer_end >= edge_length_)
    {
      return amplitude_;
    }
    const Field phase {
      std::numbers::pi_v<Field> * from_nearer_end / edge_length_};
    return amplitude_ / static_cast<Field>(2) *
      (static_cast<Field>(1) - std::cos(phase));
  }

  /// Where the gust is over, m.
  COSMOS_HOST_DEVICE Field end() const
  {
    return start_ + length();
  }

  COSMOS_HOST_DEVICE Field length() const
  {
    return static_cast<Field>(2) * edge_length_ + plateau_length_;
  }
};

/// NASA's quasi-square gust with one percent risk, m/s, from the height of its
/// base above the ground, m: G08 Eq. (2.74), p. 2-77.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field design_gust_speed(const Field height)
{
  const Field low {static_cast<Field>(6)};
  const Field high {static_cast<Field>(9)};
  const Field bottom {static_cast<Field>(300)};
  const Field top {static_cast<Field>(1000)};
  if (height < bottom)
  {
    return low;
  }
  if (height > top)
  {
    return high;
  }
  return low + (high - low) * ((height - bottom) / (top - bottom));
}

/// The change of a Gaussian velocity with Dryden's longitudinal correlation
/// over half_width, from zero, that |eta| < quantile bounds, m/s:
/// quantile sigma sqrt(1 - exp(-2 delta / L)), written so that a short gust
/// keeps its digits (section 4.2).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field gust_speed_in_turbulence(
  const Field standard_deviation,
  const Field scale_length,
  const Field half_width,
  const Field quantile)
{
  const Field t {std::tanh(half_width / scale_length)};
  return quantile * standard_deviation *
    std::sqrt(static_cast<Field>(2) * t / (static_cast<Field>(1) + t));
}

//------------------------------------------------------------------------------
// Continuous turbulence, section 5.
//------------------------------------------------------------------------------

/// The six normal numbers that one step of turbulence uses: two for the axis
/// along the mean wind, two for the one across it, two for the vertical.
template <std::floating_point Field = double>
using TurbulenceNormals = Numerical::Random::RandomNumbers<Field, 6>;

template <std::floating_point Field = double>
COSMOS_HOST_DEVICE TurbulenceNormals<Field> turbulence_normals(
  const Numerical::Random::RandomStream& stream,
  const std::uint32_t step)
{
  const auto first {stream.template standard_normals<Field>(step, 0u)};
  const auto second {stream.template standard_normals<Field>(step, 1u)};
  return TurbulenceNormals<Field> {{
    first[0], first[1], first[2], first[3], second[0], second[1]}};
}

/// The Cholesky factor of the covariance of the noise that gathers in one step.
template <std::floating_point Field = double>
struct DrydenNoiseFactor
{
  Field l11;
  Field l21;
  Field l22;
};

/// \param length of the step in scale lengths, positive.
///
/// The covariance is Q11 = gamma(1, x), Q12 = gamma(2, x) / 2 and
/// Q22 = gamma(3, x) / 4 for x = 2 length, each a sum of positive terms, so a
/// short step keeps its digits (section 5.6).
template <std::floating_point Field>
COSMOS_HOST_DEVICE DrydenNoiseFactor<Field> dryden_noise_factor(
  const Field length)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field three {static_cast<Field>(3)};
  const Field four {static_cast<Field>(4)};
  constexpr int terms {16};
  const Field x {two * length};
  const Field x_decayed {x * std::exp(-x)};
  const Field x_squared_decayed {x * x_decayed};
  Field gamma_3 {
    two - (x_squared_decayed + two * x_decayed + two * std::exp(-x))};
  if (x <= one)
  {
    Field term {one / three};
    Field sum {term};
    for (int k {1}; k <= terms; ++k)
    {
      term = term * x / static_cast<Field>(3 + k);
      sum += term;
    }
    gamma_3 = x * x_squared_decayed * sum;
  }
  const Field gamma_2 {(gamma_3 + x_squared_decayed) / two};
  const Field gamma_1 {gamma_2 + x_decayed};
  const Field l11 {std::sqrt(gamma_1)};
  const Field l21 {gamma_2 / two / l11};
  const Field remainder {gamma_3 / four - l21 * l21};
  // Where length^3 underflows, rounding can leave less than nothing.
  return DrydenNoiseFactor<Field> {
    l11, l21, std::sqrt(remainder < zero ? zero : remainder)};
}

/// Unit Dryden turbulence on three fixed axes: a Gaussian Markov process with
/// two states for each, in the path length measured in scale lengths. The axes
/// are those of wind_axes.
template <std::floating_point Field = double>
struct DrydenState
{
  Algebra::FixedSize::Vector3<Field> first;
  Algebra::FixedSize::Vector3<Field> second;

  /// A draw of the stationary law: covariance [[1, 1/2], [1/2, 1/2]].
  COSMOS_HOST_DEVICE static DrydenState stationary(
    const TurbulenceNormals<Field>& normals)
  {
    const Field two {static_cast<Field>(2)};
    return DrydenState {
      {{normals[0], normals[2], normals[4]}},
      {{
        (normals[0] + normals[1]) / two,
        (normals[2] + normals[3]) / two,
        (normals[4] + normals[5]) / two}}};
  }

  /// The state after a step, by the exact transition of the process. No step is
  /// too long, and one of length zero changes nothing.
  ///
  /// \param path_length relative to the mean air, m, not negative.
  /// \param scale_lengths of the three axes, m, positive.
  COSMOS_HOST_DEVICE DrydenState advanced(
    const Field path_length,
    const Algebra::FixedSize::Vector3<Field>& scale_lengths,
    const TurbulenceNormals<Field>& normals) const
  {
    DrydenState next {*this};
    for (int i {0}; i < 3; ++i)
    {
      const Field length {path_length / scale_lengths[i]};
      if (length == static_cast<Field>(0))
      {
        continue;
      }
      const DrydenNoiseFactor<Field> noise {dryden_noise_factor(length)};
      const Field decay {std::exp(-length)};
      // The product with length first: it is small where length is huge.
      const Field coupling {length * decay};
      next.first[i] = decay * first[i] + noise.l11 * normals[2 * i];
      next.second[i] = coupling * first[i] + decay * second[i] +
        noise.l21 * normals[2 * i] + noise.l22 * normals[2 * i + 1];
    }
    return next;
  }

  /// The velocity of the turbulence, m/s: the longitudinal kind along the path
  /// and the transverse kind across it (section 5.7). Every component keeps its
  /// standard deviation whatever the path. A vehicle at rest in the mean air
  /// has no path and meets the transverse kind.
  ///
  /// \param relative_velocity of the vehicle to the mean air, in these axes.
  COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> velocity(
    const Algebra::FixedSize::Vector3<Field>& relative_velocity,
    const Algebra::FixedSize::Vector3<Field>& standard_deviations) const
  {
    const Field zero {static_cast<Field>(0)};
    const Field root_2 {std::numbers::sqrt2_v<Field>};
    const Field root_3 {std::numbers::sqrt3_v<Field>};
    const Field of_first {root_3 / root_2};
    const Field of_second {(static_cast<Field>(1) - root_3) / root_2};
    const Field speed {Algebra::FixedSize::norm(relative_velocity)};
    Algebra::FixedSize::Vector3<Field> transverse {{zero, zero, zero}};
    Algebra::FixedSize::Vector3<Field> along {{zero, zero, zero}};
    Field excess {zero};
    for (int i {0}; i < 3; ++i)
    {
      transverse[i] = of_first * first[i] + of_second * second[i];
      if (speed != zero)
      {
        along[i] = relative_velocity[i] / speed;
      }
      excess += along[i] * (first[i] - transverse[i]);
    }
    return Algebra::FixedSize::Vector3<Field> {{
      standard_deviations[0] * (transverse[0] + along[0] * excess),
      standard_deviations[1] * (transverse[1] + along[1] * excess),
      standard_deviations[2] * (transverse[2] + along[2] * excess)}};
  }
};

/// Standard deviations, m/s, and scale lengths, m, along the mean wind, across
/// it and up.
template <std::floating_point Field = double>
struct DrydenParameters
{
  Algebra::FixedSize::Vector3<Field> standard_deviations;
  Algebra::FixedSize::Vector3<Field> scale_lengths;

  /// For a planet or a place that EarthTurbulence does not know.
  /// \throws std::invalid_argument for a negative deviation, a length that is
  ///   not positive, or a number that is not finite.
  static DrydenParameters create(
    const Algebra::FixedSize::Vector3<Field>& standard_deviations,
    const Algebra::FixedSize::Vector3<Field>& scale_lengths)
  {
    for (int i {0}; i < 3; ++i)
    {
      if (!(standard_deviations[i] >= static_cast<Field>(0)) ||
        !std::isfinite(standard_deviations[i]))
      {
        throw std::invalid_argument("standard deviation negative");
      }
      if (!Details::is_positive_and_finite(scale_lengths[i]))
      {
        throw std::invalid_argument("scale length not positive");
      }
    }
    return DrydenParameters {standard_deviations, scale_lengths};
  }
};

/// The turbulence that a vehicle meets, m/s: east, north, up.
///
/// \param relative_velocity of the vehicle to the mean air: east, north, up.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> turbulence_velocity(
  const HorizontalWind<Field>& mean_wind,
  const DrydenParameters<Field>& parameters,
  const DrydenState<Field>& state,
  const Algebra::FixedSize::Vector3<Field>& relative_velocity)
{
  const Algebra::FixedSize::Matrix3<Field> axes {
    wind_axes(mean_wind.direction)};
  return Algebra::FixedSize::transpose_vector_product(
    axes,
    state.velocity(
      Algebra::FixedSize::matrix_vector_product(axes, relative_velocity),
      parameters.standard_deviations));
}

enum class TurbulenceSeverity : std::int32_t
{
  Light,
  Moderate,
  Severe
};

/// Intensities and scale lengths of turbulence over flat country near sea
/// level, from the ground to 200 km (section 5.9). A class of severity is a
/// mean over the air that is turbulent to that degree.
template <std::floating_point Field = double>
struct EarthTurbulence
{
  using Table =
    Numerical::Interpolation::FixedTable<Field, maximum_wind_altitudes>;

  // At 18.3 m, and the exponents of the power laws up to 304.8 m.
  DrydenParameters<Field> surface_;
  Algebra::FixedSize::Vector3<Field> deviation_exponents_;
  Algebra::FixedSize::Vector3<Field> scale_exponents_;
  // From 304.8 m up.
  Table horizontal_deviations_;
  Table vertical_deviations_;
  Table horizontal_scales_;
  Table vertical_scales_;

  /// \param friction_velocity of the mean wind, m/s, positive.
  /// \throws std::invalid_argument if it is not.
  static EarthTurbulence create(
    const TurbulenceSeverity severity,
    const Field friction_velocity)
  {
    if (!Details::is_positive_and_finite(friction_velocity))
    {
      throw std::invalid_argument("friction velocity not positive");
    }
    const auto column {static_cast<std::size_t>(severity)};
    if (column >= 3)
    {
      throw std::invalid_argument("not a severity of the table");
    }
    // Standard deviation of every component at 304.8 m, m/s. Severe: G08 Table
    // 2-70. Moderate: between NASA TM-4168's 1.25 at 0 km and 1.65 at 1 km.
    // Light is an estimate, one tenth of moderate, as in every row below.
    constexpr double top_deviations[3] {0.137, 1.37, 3.95};
    // NASA TM-4168 pp. 26, 27; light from G08 Table 2-71 with the altitudes
    // corrected (section 8).
    struct Row
    {
      double kilometres;
      // Horizontal and vertical, m/s: light, moderate, severe.
      double deviations[3][2];
      // Horizontal and vertical, km.
      double scales[2];
    };
    constexpr Row rows[] {
      {1.0, {{0.17, 0.14}, {1.65, 1.36}, {3.90, 3.21}}, {0.832, 0.624}},
      {2.0, {{0.17, 0.14}, {1.65, 1.43}, {4.35, 3.78}}, {0.902, 0.831}},
      {4.0, {{0.20, 0.17}, {2.04, 1.68}, {6.24, 5.13}}, {1.04, 0.972}},
      {6.0, {{0.21, 0.17}, {2.13, 1.69}, {7.16, 5.69}}, {1.04, 1.01}},
      {8.0, {{0.22, 0.17}, {2.15, 1.69}, {7.59, 5.98}}, {1.04, 0.98}},
      {10.0, {{0.22, 0.17}, {2.23, 1.73}, {7.72, 6.00}}, {1.23, 1.10}},
      {12.0, {{0.25, 0.18}, {2.47, 1.79}, {7.89, 5.71}}, {1.80, 1.54}},
      {14.0, {{0.26, 0.19}, {2.62, 1.91}, {6.93, 5.05}}, {2.82, 2.12}},
      {16.0, {{0.24, 0.21}, {2.44, 2.10}, {5.00, 4.31}}, {3.40, 2.60}},
      {18.0, {{0.22, 0.21}, {2.21, 2.07}, {4.07, 3.81}}, {5.00, 3.34}},
      {20.0, {{0.23, 0.20}, {2.26, 1.99}, {3.85, 3.38}}, {8.64, 4.41}},
      {25.0, {{0.27, 0.21}, {2.71, 2.09}, {4.34, 3.34}}, {12.0, 6.56}},
      {30.0, {{0.37, 0.24}, {3.73, 2.39}, {5.60, 3.59}}, {28.6, 8.88}},
      {35.0, {{0.46, 0.26}, {4.59, 2.58}, {6.89, 3.87}}, {35.4, 8.33}},
      {40.0, {{0.53, 0.29}, {5.26, 2.87}, {7.89, 4.30}}, {42.6, 6.20}},
      {45.0, {{0.62, 0.33}, {6.22, 3.25}, {9.33, 4.88}}, {50.1, 5.20}},
      {50.0, {{0.73, 0.42}, {7.27, 4.21}, {10.90, 6.31}}, {57.9, 5.30}},
      {55.0, {{0.87, 0.44}, {8.70, 4.40}, {13.06, 6.60}}, {66.0, 6.00}},
      {60.0, {{1.01, 0.44}, {10.1, 4.42}, {15.1, 6.63}}, {74.4, 6.80}},
      {65.0, {{1.13, 0.41}, {11.3, 4.05}, {16.9, 6.00}}, {83.2, 7.50}},
      {70.0, {{1.59, 0.50}, {15.9, 5.04}, {23.8, 7.50}}, {92.3, 8.20}},
      {75.0, {{1.92, 0.63}, {19.2, 6.30}, {28.7, 9.50}}, {102.0, 9.00}},
      {80.0, {{2.26, 0.83}, {22.6, 8.30}, {33.8, 12.4}}, {111.0, 9.70}},
      {85.0, {{2.73, 1.03}, {27.3, 10.3}, {40.9, 15.4}}, {121.0, 10.4}},
      {90.0, {{3.32, 1.18}, {33.2, 11.8}, {49.8, 17.7}}, {132.0, 11.2}},
      {100.0, {{3.56, 1.14}, {35.6, 11.4}, {53.3, 17.1}}, {153.0, 12.7}},
      {120.0, {{4.23, 1.07}, {42.3, 10.7}, {63.4, 16.0}}, {200.0, 15.8}},
      {140.0, {{4.43, 1.08}, {44.3, 10.8}, {66.4, 16.1}}, {232.0, 17.6}},
      {160.0, {{4.82, 1.17}, {48.2, 11.7}, {72.2, 17.6}}, {270.0, 20.0}},
      {180.0, {{4.89, 1.18}, {48.9, 11.8}, {73.3, 17.8}}, {300.0, 22.2}},
      {200.0, {{4.95, 1.20}, {49.5, 12.0}, {74.2, 18.1}}, {300.0, 24.3}}};

    const Field top_deviation {static_cast<Field>(top_deviations[column])};
    const Field top_scale {
      static_cast<Field>(Details::boundary_layer_top_scale)};
    std::vector<Field> altitudes {static_cast<Field>(boundary_layer_top)};
    std::vector<Field> horizontal_deviations {top_deviation};
    std::vector<Field> vertical_deviations {top_deviation};
    std::vector<Field> horizontal_scales {top_scale};
    std::vector<Field> vertical_scales {top_scale};
    for (const Row& row : rows)
    {
      altitudes.push_back(static_cast<Field>(1000.0 * row.kilometres));
      horizontal_deviations.push_back(
        static_cast<Field>(row.deviations[column][0]));
      vertical_deviations.push_back(
        static_cast<Field>(row.deviations[column][1]));
      horizontal_scales.push_back(static_cast<Field>(1000.0 * row.scales[0]));
      vertical_scales.push_back(static_cast<Field>(1000.0 * row.scales[1]));
    }

    EarthTurbulence result {};
    result.surface_ = DrydenParameters<Field>::create(
      {{
        static_cast<Field>(Details::surface_deviation_along) *
          friction_velocity,
        static_cast<Field>(Details::surface_deviation_across) *
          friction_velocity,
        static_cast<Field>(Details::surface_deviation_up) *
          friction_velocity}},
      {{
        static_cast<Field>(Details::surface_scale_along),
        static_cast<Field>(Details::surface_scale_across),
        static_cast<Field>(Details::surface_scale_up)}});
    const Field span {std::log(static_cast<Field>(boundary_layer_top) /
      static_cast<Field>(reference_wind_height))};
    for (int i {0}; i < 3; ++i)
    {
      result.deviation_exponents_[i] =
        std::log(top_deviation / result.surface_.standard_deviations[i]) / span;
      result.scale_exponents_[i] =
        std::log(top_scale / result.surface_.scale_lengths[i]) / span;
    }
    result.horizontal_deviations_ =
      Table::from_knots(altitudes, horizontal_deviations);
    result.vertical_deviations_ =
      Table::from_knots(altitudes, vertical_deviations);
    result.horizontal_scales_ = Table::from_knots(altitudes, horizontal_scales);
    result.vertical_scales_ = Table::from_knots(altitudes, vertical_scales);
    return result;
  }

  /// \param height above the ground, m. It stands for the altitude too, which
  ///   is right near sea level.
  COSMOS_HOST_DEVICE DrydenParameters<Field> parameters_at(
    const Field height) const
  {
    if (height > static_cast<Field>(boundary_layer_top))
    {
      const Field horizontal_deviation {horizontal_deviations_.value(height)};
      const Field horizontal_scale {horizontal_scales_.value(height)};
      return DrydenParameters<Field> {
        {{
          horizontal_deviation,
          horizontal_deviation,
          vertical_deviations_.value(height)}},
        {{
          horizontal_scale,
          horizontal_scale,
          vertical_scales_.value(height)}}};
    }
    const Field reference {static_cast<Field>(reference_wind_height)};
    if (height <= reference)
    {
      return surface_;
    }
    const Field ratio {height / reference};
    DrydenParameters<Field> result {surface_};
    for (int i {0}; i < 3; ++i)
    {
      result.standard_deviations[i] *=
        std::pow(ratio, deviation_exponents_[i]);
      result.scale_lengths[i] *= std::pow(ratio, scale_exponents_[i]);
    }
    return result;
  }
};

} // namespace Atmosphere

#endif // ATMOSPHERE_WIND_H
