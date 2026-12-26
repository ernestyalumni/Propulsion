//------------------------------------------------------------------------------
// Random numbers from a counter, wind, turbulence and the flight condition. The
// mathematics is in documents/derivations/WindAndFlightCondition.md. The Rust
// module has its own tests; these reach the same truths by other routes.
//------------------------------------------------------------------------------
#include "Atmosphere/FlightCondition.h"
#include "Atmosphere/Wind.h"
#include "Numerical/Random/Philox.h"

#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Earth.h"
#include "Atmosphere/Planet.h"
#include "Atmosphere/PlanetaryAtmosphere.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <vector>

using Algebra::FixedSize::add;
using Algebra::FixedSize::add_scaled;
using Algebra::FixedSize::cross;
using Algebra::FixedSize::dot;
using Algebra::FixedSize::Matrix3;
using Algebra::FixedSize::matrix_vector_product;
using Algebra::FixedSize::norm;
using Algebra::FixedSize::Quaternion;
using Algebra::FixedSize::quaternion_from_axis_angle;
using Algebra::FixedSize::hamilton_product;
using Algebra::FixedSize::rotation_matrix;
using Algebra::FixedSize::scale;
using Algebra::FixedSize::subtract;
using Algebra::FixedSize::Vector3;
using Atmosphere::aerodynamic_angles;
using Atmosphere::AerodynamicAngles;
using Atmosphere::body_velocity;
using Atmosphere::design_gust_speed;
using Atmosphere::dryden_noise_factor;
using Atmosphere::DrydenNoiseFactor;
using Atmosphere::DrydenParameters;
using Atmosphere::DrydenState;
using Atmosphere::EarthTurbulence;
using Atmosphere::flight_condition;
using Atmosphere::flight_condition_at_altitude;
using Atmosphere::FlightCondition;
using Atmosphere::GeodeticPosition;
using Atmosphere::gust_speed_in_turbulence;
using Atmosphere::HorizontalWind;
using Atmosphere::kennedy_launch_wind;
using Atmosphere::kennedy_wind_envelope;
using Atmosphere::KennedySurfaceWind;
using Atmosphere::local_to_inertial;
using Atmosphere::LogarithmicSurfaceLayer;
using Atmosphere::mars_gram_2010_wind;
using Atmosphere::OneMinusCosineGust;
using Atmosphere::one_percent_risk_quantile;
using Atmosphere::Planet;
using Atmosphere::PlanetaryAtmosphere;
using Atmosphere::position_from_geodetic;
using Atmosphere::surface_frame_velocity;
using Atmosphere::SurfaceLayer;
using Atmosphere::turbulence_normals;
using Atmosphere::turbulence_velocity;
using Atmosphere::TurbulenceNormals;
using Atmosphere::TurbulenceSeverity;
using Atmosphere::wind_axes;
using Atmosphere::WindPercentile;
using Atmosphere::WindProfile;
using Numerical::Random::philox_4x32;
using Numerical::Random::philox_4x32_10;
using Numerical::Random::RandomKey;
using Numerical::Random::RandomStream;
using Numerical::Random::RandomWords;
using Numerical::Random::standard_normal_pair;
using Numerical::Random::uniform_from_word;

namespace Standard = Atmosphere::Earth;

// What a CUDA kernel takes by value.
static_assert(std::is_trivially_copyable_v<RandomWords>);
static_assert(std::is_trivially_copyable_v<RandomStream>);
static_assert(std::is_trivially_copyable_v<HorizontalWind<double>>);
static_assert(std::is_trivially_copyable_v<LogarithmicSurfaceLayer<double>>);
static_assert(std::is_trivially_copyable_v<KennedySurfaceWind<double>>);
static_assert(std::is_trivially_copyable_v<SurfaceLayer<double>>);
static_assert(std::is_trivially_copyable_v<WindProfile<double>>);
static_assert(std::is_trivially_copyable_v<WindProfile<float>>);
static_assert(std::is_trivially_copyable_v<OneMinusCosineGust<double>>);
static_assert(std::is_trivially_copyable_v<DrydenState<double>>);
static_assert(std::is_trivially_copyable_v<TurbulenceNormals<double>>);
static_assert(std::is_trivially_copyable_v<DrydenParameters<double>>);
static_assert(std::is_trivially_copyable_v<EarthTurbulence<double>>);
static_assert(std::is_trivially_copyable_v<EarthTurbulence<float>>);
static_assert(std::is_trivially_copyable_v<FlightCondition<double>>);
static_assert(std::is_trivially_copyable_v<AerodynamicAngles<double>>);

namespace GoogleUnitTests
{
namespace Atmosphere
{

namespace
{

constexpr double pi {std::numbers::pi};
constexpr double degree {pi / 180.0};
constexpr double infinity {std::numeric_limits<double>::infinity()};
constexpr double not_a_number {std::numeric_limits<double>::quiet_NaN()};

/// A statistic of a sound sample is further than this many standard errors from
/// its mean once in 15 787 times. The seeds are fixed.
constexpr double standard_errors {4.0};

/// The least value of sqrt(n) D, for the greatest distance D between a law and
/// its n samples, that a sound sample exceeds once in 10 000 times: from
/// Kolmogorov's 2 exp(-2 x^2) = 1e-4.
constexpr double kolmogorov_limit {2.2253};

using Matrix2 = double[2][2];

double kolmogorov_distance(std::vector<double> uniform)
{
  std::sort(uniform.begin(), uniform.end());
  const double n {static_cast<double>(uniform.size())};
  double distance {0.0};
  for (std::size_t i {0}; i < uniform.size(); ++i)
  {
    const double rank {static_cast<double>(i)};
    distance = std::max({
      distance, uniform[i] - rank / n, (rank + 1.0) / n - uniform[i]});
  }
  return distance * std::sqrt(n);
}

double normal_distribution(const double x)
{
  return 0.5 * std::erfc(-x / std::numbers::sqrt2);
}

/// Simpson's rule.
template <typename Function>
double integral(
  const Function& f,
  const double from,
  const double to,
  const int pairs)
{
  const double half {(to - from) / (2.0 * pairs)};
  double sum {f(from) + f(to)};
  for (int i {1}; i < 2 * pairs; ++i)
  {
    sum += (i % 2 == 1 ? 4.0 : 2.0) * f(from + half * i);
  }
  return sum * half / 3.0;
}

void expect_near(
  const Vector3<double>& found,
  const Vector3<double>& expected,
  const double tolerance)
{
  for (int i {0}; i < 3; ++i)
  {
    EXPECT_NEAR(found[i], expected[i], tolerance) << "component " << i;
  }
}

/// The product of two 32-bit words as schoolbook multiplication of their
/// halves: no 64-bit number holds it.
void schoolbook_product(
  const std::uint32_t a,
  const std::uint32_t b,
  std::uint32_t& high,
  std::uint32_t& low)
{
  const std::uint32_t mask {0xFFFFu};
  const std::uint32_t low_low {(a & mask) * (b & mask)};
  const std::uint32_t low_high {(a & mask) * (b >> 16)};
  const std::uint32_t high_low {(a >> 16) * (b & mask)};
  const std::uint32_t high_high {(a >> 16) * (b >> 16)};
  const std::uint32_t middle {
    (low_low >> 16) + (low_high & mask) + (high_low & mask)};
  low = (middle << 16) | (low_low & mask);
  high = high_high + (low_high >> 16) + (high_low >> 16) + (middle >> 16);
}

/// The path of a Dryden axis from the public step: the transition F and the
/// factor K of the noise.
void step_matrices(const double a, const int axis, Matrix2& f, Matrix2& k)
{
  const Vector3<double> lengths {{3.0, 5.0, 11.0}};
  const double path {a * lengths[axis]};
  for (int column {0}; column < 2; ++column)
  {
    DrydenState<double> start {};
    (column == 0 ? start.first : start.second)[axis] = 1.0;
    const DrydenState<double> kept {
      start.advanced(path, lengths, TurbulenceNormals<double> {})};
    f[0][column] = kept.first[axis];
    f[1][column] = kept.second[axis];
    TurbulenceNormals<double> normals {};
    normals[2 * axis + column] = 1.0;
    const DrydenState<double> gained {
      DrydenState<double> {}.advanced(path, lengths, normals)};
    k[0][column] = gained.first[axis];
    k[1][column] = gained.second[axis];
  }
}

const Vector3<double> calm {{0.0, 0.0, 0.0}};

} // namespace

//------------------------------------------------------------------------------
// Random numbers.
//------------------------------------------------------------------------------

TEST(PhiloxTests, PublishedVectorsAreReproduced)
{
  // Random123, tests/kat_vectors, lines "philox4x32 7" and "philox4x32 10".
  const RandomWords zeros {{0u, 0u, 0u, 0u}};
  const RandomWords ones {{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}};
  const RandomWords digits {
    {0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u}};
  const RandomKey zero_key {{0u, 0u}};
  const RandomKey one_key {{0xffffffffu, 0xffffffffu}};
  const RandomKey digit_key {{0xa4093822u, 0x299f31d0u}};
  const auto expect_words = [](
    const RandomWords& found, const RandomWords& expected)
  {
    for (int i {0}; i < 4; ++i)
    {
      EXPECT_EQ(found[i], expected[i]);
    }
  };
  expect_words(philox_4x32<7>(zeros, zero_key),
    {{0x5f6fb709u, 0x0d893f64u, 0x4f121f81u, 0x4f730a48u}});
  expect_words(philox_4x32<7>(ones, one_key),
    {{0x5207ddc2u, 0x45165e59u, 0x4d8ee751u, 0x8c52f662u}});
  expect_words(philox_4x32<7>(digits, digit_key),
    {{0x4dfccabau, 0x190a87f0u, 0xc47362bau, 0xb6b5242au}});
  expect_words(philox_4x32_10(zeros, zero_key),
    {{0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}});
  expect_words(philox_4x32_10(ones, one_key),
    {{0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu}});
  expect_words(philox_4x32_10(digits, digit_key),
    {{0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u}});
}

TEST(PhiloxTests, SchoolbookArithmeticGivesTheSameWords)
{
  RandomWords counter {{1u, 2u, 3u, 4u}};
  RandomKey key {{5u, 6u}};
  for (int trial {0}; trial < 300; ++trial)
  {
    RandomWords x {counter};
    for (std::uint32_t round {0}; round < 10u; ++round)
    {
      std::uint32_t left_high {};
      std::uint32_t left_low {};
      std::uint32_t right_high {};
      std::uint32_t right_low {};
      schoolbook_product(0xCD9E8D57u, x[2], left_high, left_low);
      schoolbook_product(0xD2511F53u, x[0], right_high, right_low);
      x = RandomWords {{
        left_high ^ x[1] ^ (key.entries[0] + round * 0x9E3779B9u),
        left_low,
        right_high ^ x[3] ^ (key.entries[1] + round * 0xBB67AE85u),
        right_low}};
    }
    const RandomWords found {philox_4x32_10(counter, key)};
    for (int i {0}; i < 4; ++i)
    {
      ASSERT_EQ(found[i], x[i]);
    }
    key = RandomKey {{found[0], found[3]}};
    counter = found;
  }
}

TEST(PhiloxTests, TheDrawOfTheNoteIsReproduced)
{
  // Section 11 of the note, from a separate script.
  const RandomStream stream {0x0123456789ABCDEFu, 7u, 3u};
  const std::uint32_t words[2][4] {
    {0xFCA5F771u, 0x1C085E36u, 0x7BA00836u, 0x39F3D969u},
    {0xEA8796E4u, 0x68C9179Cu, 0x2D8FA515u, 0x4B4E9595u}};
  const double normals[2][4] {
    {0.12541678011823182, 0.10309538902802731, 0.17843304623299722,
      1.193318452754647},
    {-0.35243660562027307, 0.22578600982671787, -0.5090355586850801,
      1.7869327255165413}};
  for (std::uint32_t block {0}; block < 2u; ++block)
  {
    const RandomWords drawn {stream.words(11u, block)};
    const auto found {stream.standard_normals<double>(11u, block)};
    for (int i {0}; i < 4; ++i)
    {
      EXPECT_EQ(drawn[i], words[block][i]);
      EXPECT_NEAR(found[i], normals[block][i], 1.0e-14);
    }
  }
}

TEST(PhiloxTests, UniformAndNormalNumbersFollowTheirLaws)
{
  // Kolmogorov's test against the distribution functions, along the step and
  // along the trajectory, for every one of the four numbers of a draw.
  constexpr std::uint32_t draws {20000u};
  for (const bool along_steps : {true, false})
  {
    for (int i {0}; i < 4; ++i)
    {
      std::vector<double> uniform;
      std::vector<double> normal;
      for (std::uint32_t draw {0}; draw < draws; ++draw)
      {
        const RandomStream stream {99u, along_steps ? 0u : draw, 2u};
        const std::uint32_t step {along_steps ? draw : 0u};
        uniform.push_back(stream.uniforms<double>(step, 0u)[i]);
        normal.push_back(normal_distribution(
          stream.standard_normals<double>(step, 0u)[i]));
      }
      EXPECT_LT(kolmogorov_distance(uniform), kolmogorov_limit);
      EXPECT_LT(kolmogorov_distance(normal), kolmogorov_limit);
    }
  }
}

TEST(PhiloxTests, SixNormalNumbersOfAStepAreIndependent)
{
  // The sum of the squares of six has the chi-square law with six degrees of
  // freedom, 1 - exp(-x/2) (1 + x/2 + x^2/8). A weighted sum has the normal
  // law. A number used twice, or a pair that shares its radius, breaks one.
  constexpr std::uint32_t steps {20000u};
  std::vector<double> square;
  std::vector<double> sum;
  std::vector<double> alternating;
  for (std::uint32_t step {0}; step < steps; ++step)
  {
    const auto n {turbulence_normals<double>(RandomStream {4u, 5u, 6u}, step)};
    double x {0.0};
    double s {0.0};
    double t {0.0};
    for (int i {0}; i < 6; ++i)
    {
      x += n[i] * n[i];
      s += n[i];
      t += (i % 2 == 0 ? 1.0 : -1.0) * n[i];
    }
    square.push_back(1.0 - std::exp(-x / 2.0) * (1.0 + x / 2.0 + x * x / 8.0));
    sum.push_back(normal_distribution(s / std::sqrt(6.0)));
    alternating.push_back(normal_distribution(t / std::sqrt(6.0)));
  }
  EXPECT_LT(kolmogorov_distance(square), kolmogorov_limit);
  EXPECT_LT(kolmogorov_distance(sum), kolmogorov_limit);
  EXPECT_LT(kolmogorov_distance(alternating), kolmogorov_limit);
}

TEST(PhiloxTests, TheEndsOfTheUniformNumbersAreHarmless)
{
  constexpr std::uint32_t last {0xFFFFFFFFu};
  EXPECT_EQ(uniform_from_word<double>(0u), std::ldexp(1.0, -33));
  EXPECT_EQ(uniform_from_word<double>(last), 1.0 - std::ldexp(1.0, -33));
  EXPECT_EQ(uniform_from_word<float>(last), 1.0f);
  // P(R > 6.7637...) = 2^-33 for the radius.
  const auto largest {standard_normal_pair(uniform_from_word<double>(0u), 1.0)};
  EXPECT_NEAR(std::exp(-0.5 * largest[0] * largest[0]), std::ldexp(1.0, -33),
    1.0e-23);
  for (const std::uint32_t first : {0u, last})
  {
    for (const std::uint32_t second : {0u, last})
    {
      const auto pair {standard_normal_pair(
        uniform_from_word<float>(first), uniform_from_word<float>(second))};
      EXPECT_LT(std::abs(pair[0]), 6.77f);
      EXPECT_LT(std::abs(pair[1]), 6.77f);
    }
  }
}

//------------------------------------------------------------------------------
// The mean wind.
//------------------------------------------------------------------------------

TEST(WindTests, ABalloonDriftsWithTheWind)
{
  // A balloon at rest in the air moves over the turning ellipsoid: its latitude
  // and longitude follow from the geometry of parallels and meridians alone.
  // Its inertial velocity, from the difference of two positions, is that of the
  // air, so its airspeed is zero. This ties the direction a wind comes from,
  // the local axes, their transpose and the turning of the planet together.
  const PlanetaryAtmosphere<double> air {
    Standard::us_standard_atmosphere_1976<double>()};
  for (const Planet<double>& planet :
    {Planet<double>::earth(), Planet<double>::mars().with_level_flattening()})
  {
    for (const double blowing_from : {0.0, 90.0, 200.0, 285.0})
    {
      const GeodeticPosition<double> place {0.45, -1.7, 12.0e3};
      const HorizontalWind<double> wind {60.0, blowing_from * degree};
      // Toward the north and the east, with the wind at the balloon's back.
      const double north {60.0 * std::cos((blowing_from + 180.0) * degree)};
      const double east {60.0 * std::sin((blowing_from + 180.0) * degree)};
      // Radii of curvature of the meridian and of the prime vertical.
      const double e2 {planet.first_eccentricity_squared()};
      const double w {std::sqrt(1.0 - e2 * std::pow(std::sin(0.45), 2))};
      const double prime {planet.equatorial_radius / w};
      const double meridian {prime * (1.0 - e2) / (w * w)};
      const auto position_at = [&](const double t)
      {
        return position_from_geodetic(planet, GeodeticPosition<double> {
          place.latitude + t * north / (meridian + place.altitude),
          place.longitude + t * (planet.rotation_rate +
            east / ((prime + place.altitude) * std::cos(place.latitude))),
          place.altitude});
      };
      // The central difference is off by R omega^3 h^2 / 6 = 4e-9 m/s, and by
      // the last digits of a position, 1e-9 m each, over 2 h.
      const double step {0.1};
      const double allowed {5.0e-8};
      const Vector3<double> velocity {scale(
        subtract(position_at(step), position_at(-step)), 1.0 / (2.0 * step))};
      const FlightCondition<double> condition {flight_condition(
        planet, air, local_to_inertial(place, wind.velocity()),
        position_at(0.0), velocity)};
      EXPECT_LT(condition.airspeed, allowed) << blowing_from;
      EXPECT_NEAR(condition.altitude, 12.0e3, 1.0e-8);
      // Without the wind the balloon has the speed of the wind.
      EXPECT_NEAR(
        flight_condition(planet, air, calm, position_at(0.0), velocity)
          .airspeed, 60.0, allowed);
    }
  }
}

TEST(WindTests, SpeedAndDirectionAreThoseOfTheVector)
{
  for (double from {-355.0}; from <= 355.0; from += 7.1)
  {
    const Vector3<double> v {
      HorizontalWind<double> {13.0, from * degree}.velocity()};
    const auto wind {HorizontalWind<double>::from_velocity(v[0], v[1])};
    EXPECT_NEAR(wind.speed, 13.0, 1.0e-13);
    // Turned by a right angle clockwise, north becomes east: the same vector as
    // a complex number north + i east.
    const std::complex<double> blowing {v[1], v[0]};
    EXPECT_NEAR(std::abs(blowing + std::polar(13.0, from * degree)), 0.0,
      1.0e-13);
    EXPECT_NEAR(std::abs(std::polar(1.0, wind.direction) -
      std::polar(1.0, from * degree)), 0.0, 1.0e-14);
    // The axes of the wind are a rotation whose first row is the wind.
    const Matrix3<double> axes {wind_axes(from * degree)};
    expect_near(scale(axes[0], 13.0), v, 1.0e-14);
    expect_near(cross(axes[0], axes[1]), axes[2], 1.0e-15);
    expect_near(axes[2], Vector3<double> {{0.0, 0.0, 1.0}}, 0.0);
    EXPECT_NEAR(dot(axes[0], axes[1]), 0.0, 1.0e-16);
  }
  const auto still {HorizontalWind<double>::from_velocity(-0.0, -0.0)};
  EXPECT_EQ(still.speed, 0.0);
  EXPECT_EQ(still.direction, 0.0);
}

TEST(WindTests, BetweenTwoAltitudesTheWindTurnsTheShortWay)
{
  // Whatever numbers name the directions, the path swept between two knots is
  // the angle between the two vectors.
  std::vector<double> altitudes;
  std::vector<double> speeds;
  std::vector<double> directions;
  for (int i {0}; i < 32; ++i)
  {
    altitudes.push_back(250.0 * i);
    speeds.push_back(1.0);
    directions.push_back(
      (std::fmod(137.0 * i * i + 11.0, 720.0) - 360.0) * degree);
  }
  const auto profile {
    WindProfile<double>::create(altitudes, speeds, directions)};
  for (int i {0}; i < 31; ++i)
  {
    const Vector3<double> from {profile.wind_at(250.0 * i).velocity()};
    const Vector3<double> to {profile.wind_at(250.0 * (i + 1)).velocity()};
    expect_near(from,
      HorizontalWind<double> {1.0, directions[static_cast<std::size_t>(i)]}
        .velocity(), 1.0e-13);
    double swept {0.0};
    Vector3<double> before {from};
    for (int j {1}; j <= 50; ++j)
    {
      const Vector3<double> now {
        profile.wind_at(250.0 * i + 5.0 * j).velocity()};
      swept += std::asin(norm(cross(before, now)));
      before = now;
    }
    EXPECT_NEAR(swept, std::acos(std::clamp(dot(from, to), -1.0, 1.0)), 1.0e-7);
  }
}

TEST(WindTests, TheLogarithmicLawIsTheIntegralOfItsStress)
{
  // dU/dz = u* / (kappa z), from the roughness length, where U is zero.
  const double roughness {0.2};
  const auto law {LogarithmicSurfaceLayer<double>::create(11.6, 18.3,
    roughness)};
  for (const double height : {0.3, 2.0, 18.3, 150.0})
  {
    const double from_stress {integral(
      [&](const double z) { return law.friction_velocity() / (0.4 * z); },
      roughness, height, 50000)};
    EXPECT_NEAR(law.mean_speed(height), from_stress, 1.0e-8);
  }
  EXPECT_NEAR(law.mean_speed(18.3), 11.6, 1.0e-14);
  for (const double height : {roughness, 0.0, -3.0})
  {
    EXPECT_EQ(law.mean_speed(height), 0.0);
  }
}

TEST(WindTests, TheGroundWindAtKennedyIsThatOfNasa)
{
  // SLS-SPEC-159 revision I, Tables 3.1.3-1 and 3.1.3-2: transport to the pad
  // and the unfueled vehicle on it. Height, m; peak and ten-minute mean, m/s.
  // The reference speeds are rounded to 0.05 m/s.
  const double heights[] {10.0, 18.3, 30.0, 60.0, 90.0, 120.0, 150.0};
  const struct
  {
    double reference;
    double peak[7];
    double mean[7];
  } cases[] {
    {30.8, {28.6, 30.8, 32.7, 35.6, 37.4, 38.8, 39.8},
      {17.9, 20.5, 22.7, 26.1, 28.3, 29.9, 31.1}},
    {38.3, {36.0, 38.3, 40.3, 43.3, 45.2, 46.6, 47.7},
      {22.5, 25.4, 28.0, 31.8, 34.2, 35.9, 37.3}}};
  for (const auto& [reference, peak, mean] : cases)
  {
    const auto wind {KennedySurfaceWind<double>::create(reference)};
    for (int i {0}; i < 7; ++i)
    {
      EXPECT_NEAR(wind.peak_speed(heights[i]), peak[i], 0.1);
      EXPECT_NEAR(wind.mean_speed(heights[i]), mean[i], 0.1);
    }
  }
}

TEST(WindTests, TheGustFactorIsThatOfNasaDownToWeakWinds)
{
  // NASA/TM-2008-215633, Table 2-25, p. 2-23: heights in m, factors for hourly
  // peak winds of 9, 18 and 25 knots at 18.3 m. The wind speeds are printed to
  // 0.005 m/s and the factors to 0.0005.
  const double heights[] {10.0, 18.3, 30.5, 61.0, 91.4, 121.9, 152.4};
  const struct
  {
    double reference;
    double factors[7];
  } rows[] {
    {4.63, {1.868, 1.812, 1.767, 1.710, 1.679, 1.658, 1.642}},
    {9.27, {1.676, 1.594, 1.532, 1.459, 1.421, 1.395, 1.377}},
    {12.90, {1.634, 1.545, 1.480, 1.403, 1.365, 1.339, 1.321}}};
  for (const auto& [reference, factors] : rows)
  {
    const auto wind {KennedySurfaceWind<double>::create(reference)};
    for (int i {0}; i < 7; ++i)
    {
      EXPECT_NEAR(wind.gust_factor(heights[i]), factors[i], 1.5e-3)
        << reference << " " << heights[i];
    }
  }
  // NASA states the law from 4 m/s. Below 2.15 m/s it would let gusts grow with
  // height against the mean.
  EXPECT_NO_THROW(KennedySurfaceWind<double>::create(4.0));
  for (const double bad :
    {3.999, 2.0, 0.0, -17.7, not_a_number, infinity})
  {
    EXPECT_THROW(KennedySurfaceWind<double>::create(bad),
      std::invalid_argument);
  }
}

TEST(WindTests, TheLaunchWindHasNoJumpAndTheSlopesOfItsLayers)
{
  const double ground {-29.0};
  const auto profile {
    kennedy_launch_wind(WindPercentile::NinetyNine, 1.5 * pi, ground)};
  const auto law {KennedySurfaceWind<double>::create(17.7)};
  // From one metre up the slope is nowhere above that of the mean there.
  const double steepest {law.mean_speed(1.1) - law.mean_speed(1.0)};
  double before {profile.wind_at(ground + 1.0).speed};
  for (double height {1.1}; height < 1500.0; height += 0.1)
  {
    const double now {profile.wind_at(ground + height).speed};
    EXPECT_GE(now, before - 1.0e-12) << height;
    EXPECT_LE(now - before, 1.01 * steepest) << height;
    before = now;
  }
  const double held {law.mean_speed(150.0)};
  EXPECT_NEAR(held, 20.2, 0.1);
  const auto area = [&](const double from, const double to)
  {
    return integral([&](const double height)
      { return profile.wind_at(ground + height).speed; }, from, to, 200);
  };
  EXPECT_NEAR(area(150.0, 300.0), 150.0 * held, 1.0e-9);
  EXPECT_NEAR(area(300.0, 1029.0), 729.0 * 0.5 * (held + 24.0), 1.0e-9);
  EXPECT_EQ(profile.wind_at(ground - 5.0).speed, 0.0);
  EXPECT_EQ(profile.wind_at(ground + 5.0).direction, 1.5 * pi);
  EXPECT_TRUE(std::isnan(profile.wind_at(not_a_number).speed));
}

TEST(WindTests, TheSourcedProfilesHaveThePublishedValues)
{
  // NASA/TM-2008-215633, Table 2-72, by rows of altitude.
  const struct
  {
    double kilometres;
    double speeds[5];
  } rows[] {
    {1.0, {8.0, 13.0, 16.0, 19.0, 24.0}},
    {6.0, {23.0, 31.0, 39.0, 44.0, 52.0}},
    {11.0, {43.0, 55.0, 66.0, 73.0, 88.0}},
    {13.0, {43.0, 56.0, 67.0, 74.0, 86.0}},
    {40.0, {43.0, 57.0, 70.0, 78.0, 88.0}},
    {50.0, {75.0, 83.0, 91.0, 95.0, 104.0}},
    {80.0, {15.0, 22.0, 28.0, 30.0, 37.0}}};
  const WindPercentile percentiles[] {
    WindPercentile::Fifty, WindPercentile::SeventyFive, WindPercentile::Ninety,
    WindPercentile::NinetyFive, WindPercentile::NinetyNine};
  for (int column {0}; column < 5; ++column)
  {
    const auto envelope {kennedy_wind_envelope(percentiles[column], 4.7)};
    for (const auto& [kilometres, speeds] : rows)
    {
      const auto wind {envelope.wind_at(1000.0 * kilometres)};
      EXPECT_EQ(wind.speed, speeds[column]);
      EXPECT_EQ(wind.direction, 4.7);
    }
    EXPECT_EQ(envelope.last_altitude(), 80.0e3);
  }
  // NASA/TM-2014-217499, Appendix C: 0, 40, 45, 50 and 90 km.
  const auto mars {mars_gram_2010_wind<double>()};
  expect_near(mars.wind_at(0.0).velocity(), {{2.8, -7.9, 0.0}}, 1.0e-13);
  expect_near(mars.wind_at(40.0e3).velocity(), {{-89.0, -9.0, 0.0}}, 1.0e-13);
  expect_near(mars.wind_at(45.0e3).velocity(), {{-86.7, -12.8, 0.0}}, 1.0e-12);
  expect_near(mars.wind_at(50.0e3).velocity(), {{-86.4, 12.2, 0.0}}, 1.0e-12);
  expect_near(mars.wind_at(90.0e3).velocity(), {{8.6, -12.5, 0.0}}, 1.0e-13);
  EXPECT_EQ(mars.last_altitude(), 90.0e3);
}

TEST(WindTests, WhatIsNotAWindIsRefused)
{
  using Profile = WindProfile<double>;
  const std::vector<double> none;
  const std::vector<double> one {1.0};
  const std::vector<double> two {1.0, 2.0};
  EXPECT_THROW(Profile::create(none, none, none), std::invalid_argument);
  EXPECT_THROW(Profile::create(two, one, two), std::invalid_argument);
  EXPECT_THROW(Profile::create(two, two, one), std::invalid_argument);
  EXPECT_THROW(Profile::from_velocities(two, one, two), std::invalid_argument);
  EXPECT_THROW(Profile::from_velocities(two, two, one), std::invalid_argument);
  EXPECT_THROW(Profile::create(std::vector<double> {2.0, 2.0}, two, two),
    std::invalid_argument);
  std::vector<double> many;
  for (int i {0}; i < 33; ++i)
  {
    many.push_back(0.1 * i);
  }
  EXPECT_THROW(Profile::create(many, many, many), std::invalid_argument);
  many.pop_back();
  EXPECT_NO_THROW(Profile::create(many, many, many));
  for (const double bad : {-1.0, not_a_number, infinity})
  {
    const std::vector<double> speed {bad};
    EXPECT_THROW(Profile::create(one, speed, one), std::invalid_argument);
    EXPECT_THROW(LogarithmicSurfaceLayer<double>::create(bad, 10.0, 0.1),
      std::invalid_argument);
    EXPECT_THROW(OneMinusCosineGust<double>::create(bad, 0.0, 1.0, 0.0),
      std::invalid_argument);
    EXPECT_THROW(
      DrydenParameters<double>::create({{1.0, bad, 1.0}}, {{1.0, 1.0, 1.0}}),
      std::invalid_argument);
    EXPECT_THROW(
      DrydenParameters<double>::create({{1.0, 1.0, 1.0}}, {{1.0, bad, 1.0}}),
      std::invalid_argument);
    EXPECT_THROW(
      EarthTurbulence<double>::create(TurbulenceSeverity::Severe, bad),
      std::invalid_argument);
    EXPECT_THROW(OneMinusCosineGust<double>::create(1.0, 0.0, bad, 0.0),
      std::invalid_argument);
    EXPECT_THROW(OneMinusCosineGust<double>::create(1.0, 0.0, 1.0, bad),
      std::invalid_argument);
  }
  // 270 is an angle in degrees.
  for (const double bad : {270.0, -6.3, not_a_number})
  {
    const std::vector<double> direction {bad};
    EXPECT_THROW(Profile::create(one, one, direction), std::invalid_argument);
  }
  EXPECT_THROW(OneMinusCosineGust<double>::create(1.0, 0.0, 0.0, 1.0),
    std::invalid_argument);
  EXPECT_THROW(OneMinusCosineGust<double>::create(1.0, infinity, 1.0, 1.0),
    std::invalid_argument);
  EXPECT_THROW(
    DrydenParameters<double>::create({{1.0, 1.0, 1.0}}, {{1.0, 0.0, 1.0}}),
    std::invalid_argument);
  EXPECT_THROW(EarthTurbulence<double>::create(TurbulenceSeverity::Severe, 0.0),
    std::invalid_argument);
  for (const double roughness : {0.0, -0.1, 10.0, 11.0, not_a_number})
  {
    EXPECT_THROW(LogarithmicSurfaceLayer<double>::create(5.0, 10.0, roughness),
      std::invalid_argument);
  }
  EXPECT_THROW(LogarithmicSurfaceLayer<double>::create(5.0, infinity, 0.1),
    std::invalid_argument);
  const auto envelope {kennedy_wind_envelope(WindPercentile::Fifty, 0.0)};
  const auto layer {SurfaceLayer<double>::from(
    LogarithmicSurfaceLayer<double>::create(8.0, 10.0, 0.01))};
  for (const double ground : {700.0, 9000.0, not_a_number, -infinity})
  {
    EXPECT_THROW(envelope.with_surface_layer(ground, layer),
      std::invalid_argument);
  }
  EXPECT_NEAR(envelope.with_surface_layer(699.0, layer).wind_at(709.0).speed,
    8.0, 1.0e-13);
}

//------------------------------------------------------------------------------
// The discrete gust.
//------------------------------------------------------------------------------

TEST(GustTests, SlopeIsContinuousAndNowhereSteeperThanItsLimit)
{
  // A second difference that stays below the greatest second derivative
  // pi^2 A / (2 delta^2) everywhere, joints included, leaves no corner.
  const double amplitude {9.0};
  const double edge {30.0};
  const double step {0.01};
  for (const double plateau : {0.0, 100.0})
  {
    const auto gust {
      OneMinusCosineGust<double>::create(amplitude, 500.0, edge, plateau)};
    EXPECT_EQ(gust.end(), 560.0 + plateau);
    double steepest {0.0};
    double greatest {0.0};
    for (double x {490.0}; x < gust.end() + 10.0; x += 0.03)
    {
      const double left {gust.speed(x - step)};
      const double middle {gust.speed(x)};
      const double right {gust.speed(x + step)};
      steepest = std::max(steepest, std::abs(right - left) / (2.0 * step));
      greatest = std::max(greatest, middle);
      EXPECT_LE(std::abs(right - 2.0 * middle + left) / (step * step),
        pi * pi * amplitude / (2.0 * edge * edge) * 1.0001);
      if (x <= 500.0 || x >= gust.end())
      {
        EXPECT_EQ(middle, 0.0);
      }
    }
    EXPECT_NEAR(steepest, pi * amplitude / (2.0 * edge), 1.0e-5);
    EXPECT_NEAR(greatest, amplitude, 1.0e-4);
    // int (1 - cos)^2 / 4 over one edge is 3 delta / 8.
    const double energy {integral([&](const double x)
      { return gust.speed(x) * gust.speed(x); }, 500.0, gust.end(),
      static_cast<int>(gust.end() - 500.0) * 10)};
    EXPECT_NEAR(energy, amplitude * amplitude * (0.75 * edge + plateau),
      1.0e-6);
  }
  const auto gust {OneMinusCosineGust<double>::create(9.0, 0.0, 30.0, 0.0)};
  EXPECT_TRUE(std::isnan(gust.speed(not_a_number)));
}

TEST(GustTests, DesignGustGrowsFromSixToNine)
{
  EXPECT_EQ(design_gust_speed(-100.0), 6.0);
  EXPECT_EQ(design_gust_speed(300.0), 6.0);
  EXPECT_NEAR(design_gust_speed(300.0 + 700.0 / 3.0), 7.0, 1.0e-14);
  EXPECT_EQ(design_gust_speed(1000.0), 9.0);
  EXPECT_EQ(design_gust_speed(80.0e3), 9.0);
  EXPECT_TRUE(std::isnan(design_gust_speed(not_a_number)));
}

TEST(GustTests, AGustIsTheNoiseThatTurbulenceGathersOverItsHalfWidth)
{
  // Given that the longitudinal turbulence is zero at the foot of the gust, its
  // deviation a half-width later is l11 of the exact step: another formula for
  // sigma sqrt(1 - rho^2).
  for (const double ratio : {1.0e-9, 1.0e-3, 0.2, 0.9, 7.0})
  {
    const double from_step {
      1.7 * 3.0 * dryden_noise_factor(ratio).l11};
    EXPECT_NEAR(gust_speed_in_turbulence(3.0, 500.0, 500.0 * ratio, 1.7) /
      from_step, 1.0, 2.0e-15);
  }
  EXPECT_NEAR(std::erfc(one_percent_risk_quantile / std::numbers::sqrt2), 0.01,
    1.0e-16);
}

TEST(GustTests, NasaModerateGustsFollowFromModerateTurbulence)
{
  // SLS-SPEC-159 revision I, Table 3.2.5-1, pp. 63, 64: moderate gusts in m/s
  // for half-widths of 30, 60, ..., 300 m.
  const struct
  {
    double kilometres;
    double gusts[10];
  } rows[] {
    {1.0, {1.12, 1.56, 1.87, 2.13, 2.34, 2.52, 2.68, 2.81, 2.94, 3.05}},
    {2.0, {1.08, 1.50, 1.81, 2.05, 2.26, 2.44, 2.59, 2.73, 2.85, 2.96}},
    {8.0, {1.31, 1.83, 2.21, 2.51, 2.77, 3.00, 3.19, 3.37, 3.52, 3.67}},
    {14.0, {0.98, 1.38, 1.68, 1.93, 2.14, 2.34, 2.51, 2.67, 2.82, 2.95}},
    {18.0, {0.62, 0.88, 1.07, 1.23, 1.37, 1.50, 1.62, 1.72, 1.82, 1.91}},
    {35.0, {0.49, 0.69, 0.84, 0.97, 1.09, 1.19, 1.28, 1.37, 1.45, 1.53}},
    {55.0, {0.68, 0.96, 1.17, 1.35, 1.51, 1.65, 1.78, 1.91, 2.02, 2.13}},
    {75.0, {1.20, 1.70, 2.08, 2.40, 2.68, 2.94, 3.17, 3.39, 3.59, 3.79}},
    {90.0, {1.82, 2.58, 3.16, 3.64, 4.07, 4.46, 4.82, 5.15, 5.46, 5.76}}};
  const auto turbulence {
    EarthTurbulence<double>::create(TurbulenceSeverity::Moderate, 1.0)};
  for (const auto& [kilometres, gusts] : rows)
  {
    const auto at {turbulence.parameters_at(1000.0 * kilometres)};
    for (int i {0}; i < 10; ++i)
    {
      EXPECT_NEAR(gust_speed_in_turbulence(at.standard_deviations[0],
        at.scale_lengths[0], 30.0 * (i + 1), one_percent_risk_quantile),
        gusts[i], 0.0051) << kilometres << " km";
    }
  }
}

//------------------------------------------------------------------------------
// Continuous turbulence.
//------------------------------------------------------------------------------

TEST(DrydenTests, TheStepSolvesItsDifferentialEquations)
{
  // dF/ds = A F and dQ/ds = A Q + Q A^T + B B^T with A = [[-1, 0], [1, -1]] and
  // B = (sqrt 2, 0), from F = 1 and Q = 0, by classical Runge-Kutta.
  using State = std::vector<double>;
  const auto derivative = [](const State& y) -> State
  {
    // y = F11, F21, F22, Q11, Q12, Q22.
    return {
      -y[0], y[0] - y[1], -y[2],
      -2.0 * y[3] + 2.0, y[3] - 2.0 * y[4], 2.0 * y[4] - 2.0 * y[5]};
  };
  const auto moved = [](const State& y, const double h, const State& k)
  {
    State result {y};
    for (std::size_t i {0}; i < y.size(); ++i)
    {
      result[i] += h * k[i];
    }
    return result;
  };
  for (const double a : {0.02, 0.5, 0.8, 4.0})
  {
    State y {1.0, 0.0, 1.0, 0.0, 0.0, 0.0};
    constexpr int steps {4000};
    const double h {a / steps};
    for (int step {0}; step < steps; ++step)
    {
      const State k1 {derivative(y)};
      const State k2 {derivative(moved(y, h / 2.0, k1))};
      const State k3 {derivative(moved(y, h / 2.0, k2))};
      const State k4 {derivative(moved(y, h, k3))};
      for (std::size_t i {0}; i < y.size(); ++i)
      {
        y[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
      }
    }
    for (int axis {0}; axis < 3; ++axis)
    {
      Matrix2 f;
      Matrix2 k;
      step_matrices(a, axis, f, k);
      EXPECT_NEAR(f[0][0], y[0], 1.0e-13);
      EXPECT_EQ(f[0][1], 0.0);
      EXPECT_NEAR(f[1][0], y[1], 1.0e-13);
      EXPECT_NEAR(f[1][1], y[2], 1.0e-13);
      EXPECT_EQ(k[0][1], 0.0);
      EXPECT_NEAR(k[0][0] * k[0][0], y[3], 1.0e-12);
      EXPECT_NEAR(k[1][0] * k[0][0], y[4], 1.0e-12);
      EXPECT_NEAR(k[1][0] * k[1][0] + k[1][1] * k[1][1], y[5], 1.0e-12);
    }
  }
}

TEST(DrydenTests, AFlightStartsWithWhatALongPathEndsWith)
{
  // After 45 scale lengths nothing is left of the start but exp(-45) = 3e-20.
  // What is there then is the stationary law, whatever was there before. The
  // same normal numbers have to give it to a new flight.
  const Vector3<double> lengths {{700.0, 700.0, 700.0}};
  const DrydenState<double> before {{{9.0, -9.0, 9.0}}, {{-9.0, 9.0, 9.0}}};
  for (int i {0}; i < 6; ++i)
  {
    TurbulenceNormals<double> normals {};
    normals[i] = 1.0;
    const auto late {before.advanced(45.0 * 700.0, lengths, normals)};
    const auto start {DrydenState<double>::stationary(normals)};
    expect_near(start.first, late.first, 1.0e-15);
    expect_near(start.second, late.second, 1.0e-15);
  }
}

TEST(DrydenTests, ShortStepsKeepTheirDigits)
{
  // Q for a << 1 by the Taylor series of its integrals, where the closed form
  // has lost every digit: 2 a (1 - a), a^2 (1 - 4a/3), a^3 (2/3 - a), and the
  // unexplained part a^3 / 6 (1 - a) of the second noise.
  for (const double a : {1.0e-9, 1.0e-7, 1.0e-6})
  {
    const DrydenNoiseFactor<double> k {dryden_noise_factor(a)};
    const double allowed {4.0 * a * a + 4.0e-15};
    EXPECT_NEAR(k.l11 * k.l11 / (2.0 * a * (1.0 - a)), 1.0, allowed);
    EXPECT_NEAR(k.l11 * k.l21 / (a * a * (1.0 - 4.0 * a / 3.0)), 1.0, allowed);
    EXPECT_NEAR(k.l22 * k.l22 / (a * a * a / 6.0 * (1.0 - a)), 1.0, allowed);
  }
  // The two branches of the third gamma function meet at a = 1/2.
  const auto below {dryden_noise_factor(0.5)};
  const auto above {dryden_noise_factor(std::nextafter(0.5, 1.0))};
  EXPECT_NEAR(above.l22 / below.l22, 1.0, 2.0e-14);
  // Nothing breaks at the ends of the range of either precision.
  for (const float a : {1.0e-45f, 1.0e-30f, 1.0e-12f, 50.0f, 1.0e38f})
  {
    const auto k {dryden_noise_factor(a)};
    EXPECT_TRUE(k.l11 <= 1.0f && k.l21 <= 0.5000001f && k.l22 <= 0.5000001f);
    EXPECT_TRUE(k.l11 >= 0.0f && k.l21 >= 0.0f && k.l22 >= 0.0f);
  }
}

TEST(DrydenTests, TheTransferFunctionHasTheFoldedSpectrum)
{
  // The filter z(k+1) = F z(k) + K eta(k), u = C z has the two-sided density
  // |C (e^(i theta) - F)^-1 K|^2 / (2 pi) per radian per sample. The Fourier
  // series of the correlation exp(-k a) is sinh a / (cosh a - cos theta), and
  // that of (1 - k a / 2) exp(-k a) is the same plus a/2 times its derivative
  // with respect to a. No sum is cut off on either side.
  for (const double a : {1.0e-3, 0.05, 0.4, 2.5})
  {
    Matrix2 f;
    Matrix2 k;
    step_matrices(a, 1, f, k);
    for (const double theta : {1.0e-4, 0.03, 0.6, 1.9, pi})
    {
      const double difference {std::cosh(a) - std::cos(theta)};
      const double along {std::sinh(a) / difference};
      const double across {along + a / 2.0 *
        (1.0 - std::cosh(a) * std::cos(theta)) / (difference * difference)};
      for (const bool longitudinal : {true, false})
      {
        // The output map C, read off the module for flight along and across
        // axis 1.
        const Vector3<double> flight {
          longitudinal ? Vector3<double> {{0.0, 1.0, 0.0}} :
            Vector3<double> {{1.0, 0.0, 0.0}}};
        DrydenState<double> unit {};
        unit.first[1] = 1.0;
        const double c1 {unit.velocity(flight, {{1.0, 1.0, 1.0}})[1]};
        unit = DrydenState<double> {};
        unit.second[1] = 1.0;
        const double c2 {unit.velocity(flight, {{1.0, 1.0, 1.0}})[1]};
        using Complex = std::complex<double>;
        // e^(i theta) - F11 without cancellation, then the triangular solve.
        const Complex pole {
          -std::expm1(-a) - 2.0 * std::pow(std::sin(theta / 2.0), 2),
          std::sin(theta)};
        double density {0.0};
        for (int cause {0}; cause < 2; ++cause)
        {
          const Complex x1 {k[0][cause] / pole};
          const Complex x2 {(k[1][cause] + f[1][0] * x1) / pole};
          density += std::norm(c1 * x1 + c2 * x2);
        }
        EXPECT_NEAR(density / (longitudinal ? along : across), 1.0, 1.0e-9)
          << a << " " << theta;
        if (a == 1.0e-3 && theta < 0.05)
        {
          // Well sampled it is NASA's continuous density: NASA/TM-2008-215633
          // Eqs. (2.105), (2.106), here two-sided and per radian of s.
          const double nu {theta / a};
          const double one {1.0 + nu * nu};
          const double continuous {longitudinal ? 2.0 / one :
            (1.0 + 3.0 * nu * nu) / (one * one)};
          EXPECT_NEAR(density * a / continuous, 1.0, 3.0e-4);
        }
      }
    }
  }
}

TEST(DrydenTests, SampledTurbulenceIsIsotropicInEveryDirection)
{
  // Every trajectory flies in a direction of its own over a path of its own.
  // With one sigma and one L the tensor of the products u_i(0) u_j(s) has to be
  // g delta_ij + (f - g) n_i n_j, isotropic Dryden turbulence. The mean of what
  // is left over is zero with a standard error of its own scatter over sqrt n.
  constexpr std::uint32_t trajectories {40000u};
  const double sigma {2.0};
  const double length {700.0};
  const HorizontalWind<double> wind {5.0, 0.7};
  const DrydenParameters<double> parameters {
    DrydenParameters<double>::create(
      {{sigma, sigma, sigma}}, {{length, length, length}})};
  double sum[3][3] {};
  double squares[3][3] {};
  for (std::uint32_t trajectory {0}; trajectory < trajectories; ++trajectory)
  {
    const RandomStream stream {2026u, trajectory, 1u};
    const auto place {
      RandomStream {2026u, trajectory, 2u}.uniforms<double>(0u, 0u)};
    const double up {2.0 * place[0] - 1.0};
    const double level {std::sqrt(1.0 - up * up)};
    const Vector3<double> velocity {{
      300.0 * level * std::cos(2.0 * pi * place[1]),
      300.0 * level * std::sin(2.0 * pi * place[1]),
      300.0 * up}};
    const double a {2.0 * place[2]};
    const auto start {
      DrydenState<double>::stationary(turbulence_normals<double>(stream, 0u))};
    const auto later {start.advanced(a * length, parameters.scale_lengths,
      turbulence_normals<double>(stream, 1u))};
    const Vector3<double> now {
      turbulence_velocity(wind, parameters, start, velocity)};
    const Vector3<double> then {
      turbulence_velocity(wind, parameters, later, velocity)};
    const double f {std::exp(-a)};
    const double g {(1.0 - a / 2.0) * f};
    for (int i {0}; i < 3; ++i)
    {
      for (int j {0}; j < 3; ++j)
      {
        const double tensor {(i == j ? g : 0.0) +
          (f - g) * velocity[i] * velocity[j] / 9.0e4};
        const double left {now[i] * then[j] / (sigma * sigma) - tensor};
        sum[i][j] += left;
        squares[i][j] += left * left;
      }
    }
  }
  const double n {trajectories};
  for (int i {0}; i < 3; ++i)
  {
    for (int j {0}; j < 3; ++j)
    {
      EXPECT_LT(std::abs(sum[i][j]) / std::sqrt(squares[i][j]),
        standard_errors) << i << j;
      // The scatter has a size: E[(x y - c)^2] = 1 + c^2 for unit normals.
      EXPECT_GT(squares[i][j] / n, 0.95);
      EXPECT_LT(squares[i][j] / n, 1.25);
    }
  }
}

TEST(DrydenTests, OneLongDescentKeepsTheVarianceOfEveryHeight)
{
  // Vehicles fall from 90 km to the ground through NASA's table, in steps of a
  // twentieth of the scale length of the place. Every velocity over the
  // deviation of its own height has mean square 1. The squares are correlated
  // by rho^2, whose integral over all lags is L for the longitudinal component
  // and less for the others: the mean over a path of S scale lengths has a
  // variance of at most 2 / S.
  const auto turbulence {
    EarthTurbulence<double>::create(TurbulenceSeverity::Severe, 1.0)};
  const HorizontalWind<double> wind {20.0, 2.0};
  const Matrix3<double> axes {wind_axes(wind.direction)};
  constexpr double share {0.05};
  double sum[3] {};
  int samples {0};
  for (std::uint32_t flight {0}; flight < 40; ++flight)
  {
    const RandomStream stream {11u, flight, 0u};
    auto state {
      DrydenState<double>::stationary(turbulence_normals<double>(stream, 0u))};
    std::uint32_t step {1u};
    for (double height {90.0e3}; height > 0.0; ++step, ++samples)
    {
      const auto at {turbulence.parameters_at(height)};
      const Vector3<double> u {matrix_vector_product(axes, turbulence_velocity(
        wind, at, state, Vector3<double> {{30.0, -10.0, -400.0}}))};
      for (int i {0}; i < 3; ++i)
      {
        sum[i] += std::pow(u[i] / at.standard_deviations[i], 2);
      }
      const double path {share * at.scale_lengths[0]};
      state = state.advanced(
        path, at.scale_lengths, turbulence_normals<double>(stream, step));
      height -= path;
    }
  }
  const double scale_lengths_flown {share * samples};
  EXPECT_GT(scale_lengths_flown, 500.0);
  for (int i {0}; i < 3; ++i)
  {
    EXPECT_NEAR(sum[i] / samples, 1.0,
      standard_errors * std::sqrt(2.0 / scale_lengths_flown)) << i;
  }
}

TEST(DrydenTests, AVehicleAtRestInTheAirMeetsTheSameGust)
{
  const DrydenState<double> state {{{0.3, -0.7, 1.9}}, {{-1.1, 0.4, 0.8}}};
  TurbulenceNormals<double> normals {{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
  for (const double path : {0.0, -0.0})
  {
    const auto next {state.advanced(path, {{31.5, 18.4, 10.0}}, normals)};
    expect_near(next.first, state.first, 0.0);
    expect_near(next.second, state.second, 0.0);
  }
  // Its turbulence is that of flight across every axis: with no n the
  // projector vanishes, and the three outputs are those of three flights at
  // right angles to them.
  const Vector3<double> one {{1.0, 1.0, 1.0}};
  const Vector3<double> still {state.velocity(calm, one)};
  EXPECT_NEAR(still[0], state.velocity({{0.0, 1.0, 0.0}}, one)[0], 1.0e-15);
  EXPECT_NEAR(still[1], state.velocity({{0.0, 0.0, 1.0}}, one)[1], 1.0e-15);
  EXPECT_NEAR(still[2], state.velocity({{1.0, 0.0, 0.0}}, one)[2], 1.0e-15);
  // The size of the velocity does not matter, only its line.
  expect_near(state.velocity({{1.0e-3, 2.0e-3, 5.0e-3}}, one),
    state.velocity({{-1.0e3, -2.0e3, -5.0e3}}, one), 1.0e-15);
}

TEST(DrydenTests, TheStepOfTheNoteIsReproduced)
{
  // Section 11 of the note, from a separate script.
  const auto normals {turbulence_normals<double>(
    RandomStream {0x0123456789ABCDEFu, 7u, 3u}, 11u)};
  const DrydenState<double> state {
    DrydenState<double> {{{0.3, -0.7, 1.9}}, {{-1.1, 0.4, 0.8}}}.advanced(
      95.0, {{832.0, 832.0, 624.0}}, normals)};
  expect_near(state.first,
    {{0.32429780482653, -0.54384186561124, 1.45111070731095}}, 1.0e-13);
  expect_near(state.second,
    {{-0.94610015143301, 0.30771241076337, 0.92745958371495}}, 1.0e-13);
  expect_near(state.velocity({{30.0, -20.0, 150.0}}, {{3.9, 3.9, 3.21}}),
    {{3.46186192696630, -3.22078680598482, 4.17569244116791}}, 1.0e-13);
}

TEST(EarthTurbulenceTests, NearTheGroundItIsThatOfTheLandingSpecification)
{
  // SLS-SPEC-159 revision I, Table 3.5.8-1, p. 298, counts heights from 10 m:
  // deviation 2.31, 1.67, 1.15 m/s with powers 0.16, 0.25, 0.36, and scale
  // length 21, 11, 5 m with powers 0.65, 0.83, 1.05, all rounded. It belongs to
  // NASA/TM-2008-215633 Table 2-70, whose friction velocity comes out as
  // 1.0107 m/s.
  const double deviations[] {2.31, 1.67, 1.15};
  const double deviation_powers[] {0.16, 0.25, 0.36};
  const double scale_powers[] {0.65, 0.83, 1.05};
  const auto turbulence {
    EarthTurbulence<double>::create(TurbulenceSeverity::Severe, 1.0107)};
  for (int axis {0}; axis < 3; ++axis)
  {
    const auto power = [&](const auto& of)
    {
      return std::log(of(turbulence.parameters_at(160.0)) /
        of(turbulence.parameters_at(40.0))) / std::log(4.0);
    };
    EXPECT_NEAR(power([&](const DrydenParameters<double>& at)
      { return at.standard_deviations[axis]; }), deviation_powers[axis], 0.005);
    EXPECT_NEAR(power([&](const DrydenParameters<double>& at)
      { return at.scale_lengths[axis]; }), scale_powers[axis], 0.012);
    for (const double height : {25.0, 100.0, 300.0})
    {
      EXPECT_NEAR(turbulence.parameters_at(height).standard_deviations[axis] /
        (deviations[axis] * std::pow(height / 10.0, deviation_powers[axis])),
        1.0, 0.02);
    }
  }
}

TEST(EarthTurbulenceTests, TheGroundLayerStartsAndEndsWhereItsSourcesSay)
{
  // NASA/TM-2008-215633 Eqs. (2.115) to (2.118) up to 18.3 m, and at 304.8 m
  // its p. 2-111 and Table 2-70 for severe turbulence. TM-4168, p. 26, puts
  // moderate turbulence between 1.25 m/s at the ground and 1.65 at 1 km.
  const double friction_velocity {0.7};
  const double deviations[] {2.5, 1.91, 1.41};
  const double lengths[] {31.5, 18.4, 10.0};
  const double moderate_top {1.25 + 0.40 * 0.3048};
  const struct
  {
    TurbulenceSeverity severity;
    double top;
  } classes[] {
    {TurbulenceSeverity::Light, moderate_top / 10.0},
    {TurbulenceSeverity::Moderate, moderate_top},
    {TurbulenceSeverity::Severe, 3.95}};
  for (const auto& [severity, top] : classes)
  {
    const auto turbulence {
      EarthTurbulence<double>::create(severity, friction_velocity)};
    const auto at_top {turbulence.parameters_at(304.8)};
    for (int axis {0}; axis < 3; ++axis)
    {
      for (const double height : {0.0, 10.0, 18.3})
      {
        const auto at {turbulence.parameters_at(height)};
        EXPECT_NEAR(at.standard_deviations[axis],
          deviations[axis] * friction_velocity, 1.0e-15);
        EXPECT_EQ(at.scale_lengths[axis], lengths[axis]);
      }
      // The table rounds to three digits.
      EXPECT_NEAR(at_top.standard_deviations[axis] / top, 1.0, 0.003);
      EXPECT_NEAR(at_top.scale_lengths[axis], 190.0, 1.0e-10);
    }
  }
}

TEST(EarthTurbulenceTests, TheClassesKeepTheRatiosTheirSourceStates)
{
  // NASA TM-4168, p. 6: severe is 1.84 times moderate at 18 km and 1.5 times
  // from 30 km up, by assumption. Light is a tenth of moderate. A digit
  // mistyped in one column shows against the others.
  const auto light {
    EarthTurbulence<double>::create(TurbulenceSeverity::Light, 1.0)};
  const auto moderate {
    EarthTurbulence<double>::create(TurbulenceSeverity::Moderate, 1.0)};
  const auto severe {
    EarthTurbulence<double>::create(TurbulenceSeverity::Severe, 1.0)};
  for (const double kilometres : {1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0,
    16.0, 18.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0,
    70.0, 75.0, 80.0, 85.0, 90.0, 100.0, 120.0, 140.0, 160.0, 180.0, 200.0})
  {
    const auto low {light.parameters_at(1000.0 * kilometres)};
    const auto middle {moderate.parameters_at(1000.0 * kilometres)};
    const auto high {severe.parameters_at(1000.0 * kilometres)};
    for (int axis {0}; axis < 3; ++axis)
    {
      EXPECT_NEAR(low.standard_deviations[axis],
        middle.standard_deviations[axis] / 10.0, 0.0051);
      if (kilometres >= 30.0)
      {
        // The coarsest rounding of the source is 6.0 for 6.075 at 65 km.
        EXPECT_NEAR(high.standard_deviations[axis] /
          (1.5 * middle.standard_deviations[axis]), 1.0, 0.0125) << kilometres;
      }
      EXPECT_EQ(low.scale_lengths[axis], high.scale_lengths[axis]);
      EXPECT_EQ(middle.scale_lengths[axis], high.scale_lengths[axis]);
    }
    // Both the class and the axis scale with the anisotropy of the source.
    EXPECT_NEAR(
      high.standard_deviations[2] / high.standard_deviations[0],
      middle.standard_deviations[2] / middle.standard_deviations[0], 0.007)
      << kilometres;
    EXPECT_EQ(high.standard_deviations[0], high.standard_deviations[1]);
    EXPECT_LE(high.standard_deviations[2], high.standard_deviations[0]);
    EXPECT_LE(high.scale_lengths[2], high.scale_lengths[0]);
  }
  const auto at_18 {severe.parameters_at(18.0e3)};
  EXPECT_NEAR(at_18.standard_deviations[0] /
    moderate.parameters_at(18.0e3).standard_deviations[0], 1.84, 0.005);
}

TEST(EarthTurbulenceTests, ItHasNoJumpFromTheGroundToSpace)
{
  for (const TurbulenceSeverity severity : {TurbulenceSeverity::Light,
    TurbulenceSeverity::Moderate, TurbulenceSeverity::Severe})
  {
    const auto turbulence {EarthTurbulence<double>::create(severity, 0.8)};
    auto before {turbulence.parameters_at(-10.0)};
    for (double height {0.1}; height < 210.0e3; height *= 1.0005)
    {
      const auto now {turbulence.parameters_at(height)};
      for (int axis {0}; axis < 3; ++axis)
      {
        // The steepest rise in the tables is that of the scale length at 25 km,
        // d ln L / d ln h = (28.6 - 12.0) / 5 * 25 / 12.0 = 6.92.
        EXPECT_NEAR(now.standard_deviations[axis] /
          before.standard_deviations[axis], 1.0, 0.0035) << height;
        EXPECT_NEAR(now.scale_lengths[axis] / before.scale_lengths[axis], 1.0,
          0.0035) << height;
      }
      before = now;
    }
    EXPECT_TRUE(std::isnan(
      turbulence.parameters_at(not_a_number).standard_deviations[0]));
  }
}

//------------------------------------------------------------------------------
// The flight condition.
//------------------------------------------------------------------------------

TEST(FlightConditionTests, AtRestOnTheGroundThereIsNoAirspeed)
{
  const PlanetaryAtmosphere<double> air {
    Standard::us_standard_atmosphere_1976<double>()};
  const Planet<double> earth {Planet<double>::earth()};
  for (const double longitude : {0.0, 1.0, -2.0})
  {
    const Vector3<double> position {{
      earth.equatorial_radius * std::cos(longitude),
      earth.equatorial_radius * std::sin(longitude), 0.0}};
    const auto condition {flight_condition(
      earth, air, calm, position, surface_frame_velocity(earth, position))};
    EXPECT_EQ(condition.airspeed, 0.0);
    EXPECT_EQ(condition.mach, 0.0);
    EXPECT_EQ(condition.dynamic_pressure, 0.0);
    EXPECT_EQ(condition.reynolds_number(9.0), 0.0);
    EXPECT_NEAR(condition.altitude, 0.0, 2.0e-9);
    // At rest among the stars the air comes from the west at the speed of a
    // point of the equator: one circumference in a sidereal day.
    const auto stopped {flight_condition(earth, air, calm, position, calm)};
    EXPECT_NEAR(stopped.airspeed, 2.0 * pi * 6378137.0 / 86164.0989, 1.0e-6);
  }
}

TEST(FlightConditionTests, DynamicPressureIsHalfGammaPressureMachSquared)
{
  // For a perfect gas rho V^2 / 2 = gamma p M^2 / 2. The left side uses the
  // density and the airspeed, the right one neither.
  const PlanetaryAtmosphere<double> air {
    Standard::us_standard_atmosphere_1976<double>()};
  const Planet<double> earth {Planet<double>::earth()};
  const Vector3<double> wind {{12.0, 30.0, -7.0}};
  const Vector3<double> velocity {{900.0, 2100.0, -450.0}};
  for (const double altitude : {0.0, 11.0e3, 47.0e3, 85.0e3})
  {
    const Vector3<double> position {position_from_geodetic(
      earth, GeodeticPosition<double> {0.5, 1.0, altitude})};
    const auto condition {
      flight_condition(earth, air, wind, position, velocity)};
    const auto& state {condition.atmosphere};
    EXPECT_NEAR(condition.dynamic_pressure / (0.5 * state.heat_capacity_ratio *
      state.pressure * condition.mach * condition.mach), 1.0, 1.0e-13);
    EXPECT_NEAR(condition.altitude, altitude, 5.0e-9);
    // Airspeed again, from the parts.
    const double rate {earth.rotation_rate};
    EXPECT_NEAR(condition.airspeed, std::hypot(
      velocity[0] + rate * position[1] - wind[0],
      velocity[1] - rate * position[0] - wind[1], velocity[2] - wind[2]),
      1.0e-12);
    const auto given {flight_condition_at_altitude(earth, air,
      condition.altitude, wind, position, velocity)};
    EXPECT_EQ(given.mach, condition.mach);
    // The two ways to the kinematic viscosity: V D / Re and mu / rho.
    EXPECT_NEAR(condition.airspeed * 9.0 / condition.reynolds_number(9.0) /
      (state.dynamic_viscosity / state.density), 1.0, 1.0e-14);
    EXPECT_NEAR(condition.knudsen_number(9.0) * 9.0 / state.mean_free_path, 1.0,
      1.0e-15);
  }
}

TEST(FlightConditionTests, SinglePrecisionFollowsDouble)
{
  // One step of a flight, as a kernel would do it, in both precisions. In
  // single precision a position of 6.4e6 m is known to 0.5 m and the speed of
  // the ground to 3e-5 m/s; everything else is good to a few units of 1.2e-7.
  const auto step = []<typename Field>(const Field height, const int trial)
  {
    const auto real = [](const double x) { return static_cast<Field>(x); };
    const Planet<Field> earth {Planet<Field>::earth()};
    const GeodeticPosition<Field> place {real(0.45), real(-1.7), height};
    const auto profile {kennedy_launch_wind<Field>(
      WindPercentile::Ninety, real(4.0), real(0.0))};
    const auto turbulence {
      EarthTurbulence<Field>::create(TurbulenceSeverity::Severe, real(1.0))};
    const HorizontalWind<Field> wind {profile.wind_at(height)};
    const DrydenParameters<Field> at {turbulence.parameters_at(height)};
    const Vector3<Field> relative {{real(80.0), real(-20.0), real(400.0)}};
    const RandomStream stream {3u, static_cast<std::uint32_t>(trial), 0u};
    const auto state {DrydenState<Field>::stationary(
      turbulence_normals<Field>(stream, 0u)).advanced(
        real(4.0), at.scale_lengths, turbulence_normals<Field>(stream, 1u))};
    const Vector3<Field> gust {turbulence_velocity(wind, at, state, relative)};
    const Vector3<Field> air {
      local_to_inertial(place, add(wind.velocity(), gust))};
    const Vector3<Field> position {position_from_geodetic(earth, place)};
    return flight_condition_at_altitude(earth,
      Standard::us_standard_atmosphere_1976<Field>(), height, air, position,
      add(surface_frame_velocity(earth, position),
        local_to_inertial(place, relative)));
  };
  int trial {0};
  for (const double height : {30.0, 250.0, 700.0, 5.5e3, 27.0e3, 71.0e3})
  {
    const auto exact {step(height, trial)};
    const auto rounded {step(static_cast<float>(height), trial)};
    EXPECT_NEAR(rounded.airspeed, exact.airspeed, 5.0e-4) << height;
    EXPECT_NEAR(rounded.mach / exact.mach, 1.0, 4.0e-6) << height;
    EXPECT_NEAR(rounded.dynamic_pressure / exact.dynamic_pressure, 1.0, 1.0e-5)
      << height;
    ++trial;
  }
}

TEST(FlightConditionTests, TheAnglesAreTwoRotations)
{
  // The velocity is that of the nose turned by beta about +z and then by
  // -alpha about +y, so the angles are those of a rotation matrix.
  for (double alpha {-179.0}; alpha < 180.0; alpha += 23.9)
  {
    for (double beta {-89.0}; beta < 90.0; beta += 17.8)
    {
      const Quaternion<double> turn {hamilton_product(
        quaternion_from_axis_angle(
          Vector3<double> {{0.0, 1.0, 0.0}}, -alpha * degree),
        quaternion_from_axis_angle(
          Vector3<double> {{0.0, 0.0, 1.0}}, beta * degree))};
      const Vector3<double> velocity {matrix_vector_product(
        rotation_matrix(turn), Vector3<double> {{250.0, 0.0, 0.0}})};
      const auto angles {aerodynamic_angles(velocity)};
      EXPECT_NEAR(angles.angle_of_attack, alpha * degree, 2.0e-14);
      EXPECT_NEAR(angles.sideslip, beta * degree, 1.0e-14);
      EXPECT_NEAR(std::sin(angles.sideslip), velocity[1] / 250.0, 1.0e-14);
      expect_near(body_velocity(250.0, angles), velocity, 1.0e-12);
    }
  }
}

TEST(FlightConditionTests, TheAnglesHaveAValueAtZeroAirspeed)
{
  for (const double u : {0.0, -0.0})
  {
    for (const double v : {0.0, -0.0})
    {
      for (const double w : {0.0, -0.0})
      {
        const auto angles {aerodynamic_angles(Vector3<double> {{u, v, w}})};
        EXPECT_EQ(angles.angle_of_attack, 0.0);
        EXPECT_EQ(angles.sideslip, 0.0);
      }
      const auto sideways {aerodynamic_angles(Vector3<double> {{u, 3.0, v}})};
      EXPECT_EQ(sideways.angle_of_attack, 0.0);
      EXPECT_NEAR(sideways.sideslip, pi / 2.0, 1.0e-15);
    }
  }
}

TEST(FlightConditionTests, TheWindBlowsOnTheHeatShieldOfABellyFirstFall)
{
  // The belly, +z of the body, points down, the nose north. A vehicle that
  // falls has the air come at its belly: alpha = 90 degrees. A wind from the
  // north then blows at the nose and lowers alpha.
  const PlanetaryAtmosphere<double> air {
    Standard::us_standard_atmosphere_1976<double>()};
  const Planet<double> earth {Planet<double>::earth()};
  const GeodeticPosition<double> place {0.45, -1.7, 5.0e3};
  const Vector3<double> position {position_from_geodetic(earth, place)};
  // Rows of the body axes in local ones: x = north, y = east, z = down.
  // Columns of the attitude matrix are those axes in inertial components.
  const Vector3<double> nose {
    local_to_inertial(place, Vector3<double> {{0.0, 1.0, 0.0}})};
  const Vector3<double> belly {
    local_to_inertial(place, Vector3<double> {{0.0, 0.0, -1.0}})};
  const Vector3<double> side {cross(belly, nose)};
  Matrix3<double> attitude {};
  for (int row {0}; row < 3; ++row)
  {
    attitude[row] = Vector3<double> {{nose[row], side[row], belly[row]}};
  }
  const Quaternion<double> q {
    Algebra::FixedSize::quaternion_from_rotation_matrix(attitude)};
  const Vector3<double> falling {add_scaled(
    surface_frame_velocity(earth, position), 70.0, belly)};
  const auto angles_in = [&](const HorizontalWind<double>& wind)
  {
    return aerodynamic_angles(flight_condition(earth, air,
      local_to_inertial(place, wind.velocity()), position, falling)
        .body_air_relative_velocity(q));
  };
  const auto still {angles_in({0.0, 0.0})};
  EXPECT_NEAR(still.angle_of_attack, pi / 2.0, 1.0e-13);
  EXPECT_NEAR(still.sideslip, 0.0, 1.0e-13);
  const auto from_north {angles_in({10.0, 0.0})};
  EXPECT_NEAR(from_north.angle_of_attack, std::atan2(70.0, 10.0), 1.0e-13);
  // +y of the body points east: a wind from there gives a positive sideslip.
  const auto from_east {angles_in({10.0, 90.0 * degree})};
  EXPECT_NEAR(from_east.sideslip, std::atan2(10.0, 70.0), 1.0e-13);
}

} // namespace Atmosphere
} // namespace GoogleUnitTests
