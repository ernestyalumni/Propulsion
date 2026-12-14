#include "Astrodynamics/InitialOrbit.h"

#include "gtest/gtest.h"

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

using Algebra::Modules::Vectors::Vector3;
using Astrodynamics::InitialOrbit::LineOfSight;
using Astrodynamics::InitialOrbit::OrbitState;
using Astrodynamics::InitialOrbit::gooding;
using Astrodynamics::InitialOrbit::herrick_gibbs_velocity;
using Astrodynamics::InitialOrbit::lambert_departure_velocity;
using Astrodynamics::InitialOrbit::modified_gooding;

namespace
{

double stumpff_c(const double z)
{
  if (std::fabs(z) < 1.0e-4)
  {
    return 0.5 - z / 24.0 + z * z / 720.0 - z * z * z / 40320.0;
  }
  if (z > 0.0)
  {
    const double root {std::sqrt(z)};
    return (1.0 - std::cos(root)) / z;
  }
  const double root {std::sqrt(-z)};
  return (std::cosh(root) - 1.0) / -z;
}

double stumpff_s(const double z)
{
  if (std::fabs(z) < 1.0e-4)
  {
    return 1.0 / 6.0 - z / 120.0 + z * z / 5040.0 - z * z * z / 362880.0;
  }
  if (z > 0.0)
  {
    const double root {std::sqrt(z)};
    return (root - std::sin(root)) / (root * z);
  }
  const double root {std::sqrt(-z)};
  return (std::sinh(root) - root) / (root * -z);
}

/// Two-body Kepler step in universal variables. Local to these tests.
OrbitState kepler_propagate(
  const Vector3<double>& position,
  const Vector3<double>& velocity,
  const double dt,
  const double gravitational_parameter)
{
  if (std::fabs(dt) < 1.0e-14)
  {
    return OrbitState{position, velocity};
  }
  const double radius_0 {position.norm()};
  const double speed_squared {velocity.dot(velocity)};
  const double radial_rate {position.dot(velocity)};
  const double alpha {2.0 / radius_0 - speed_squared / gravitational_parameter};
  const double sqrt_mu {std::sqrt(gravitational_parameter)};
  double chi {alpha > 0.0
    ? sqrt_mu * dt * alpha
    : sqrt_mu * dt / radius_0};
  for (int step_index {0}; step_index < 60; ++step_index)
  {
    const double z {alpha * chi * chi};
    const double c {stumpff_c(z)};
    const double s {stumpff_s(z)};
    const double chi_squared {chi * chi};
    const double value {radial_rate / sqrt_mu * chi_squared * c
      + (1.0 - alpha * radius_0) * chi_squared * chi * s
      + radius_0 * chi
      - sqrt_mu * dt};
    const double derivative {radial_rate / sqrt_mu * chi * (1.0 - alpha * chi_squared * s)
      + (1.0 - alpha * radius_0) * chi_squared * c
      + radius_0};
    if (derivative == 0.0)
    {
      throw std::invalid_argument("Kepler iteration is singular");
    }
    const double step {value / derivative};
    chi -= step;
    if (std::fabs(step) < 1.0e-14)
    {
      break;
    }
  }
  const double z {alpha * chi * chi};
  const double c {stumpff_c(z)};
  const double s {stumpff_s(z)};
  const double chi_squared {chi * chi};
  const double f_lagrange {1.0 - chi_squared / radius_0 * c};
  const double g_lagrange {dt - chi_squared * chi / sqrt_mu * s};
  const Vector3<double> new_position {
    position * f_lagrange + velocity * g_lagrange};
  const double radius {new_position.norm()};
  if (!(radius > 0.0))
  {
    throw std::invalid_argument("Kepler position is singular");
  }
  const double f_dot {
    sqrt_mu / (radius * radius_0) * chi * (alpha * chi_squared * s - 1.0)};
  const double g_dot {1.0 - chi_squared / radius * c};
  const Vector3<double> new_velocity {position * f_dot + velocity * g_dot};
  return OrbitState{new_position, new_velocity};
}

Vector3<double> angular_momentum(
  const Vector3<double>& position,
  const Vector3<double>& velocity)
{
  return Vector3<double>{
    position.y() * velocity.z() - position.z() * velocity.y(),
    position.z() * velocity.x() - position.x() * velocity.z(),
    position.x() * velocity.y() - position.y() * velocity.x()};
}

struct CircularSights
{
  std::vector<LineOfSight> sights;
  std::vector<Vector3<double>> positions;
  double range_first;
  double range_last;
};

CircularSights circular_sights()
{
  // Unit circular orbit in the xy plane, μ = 1. The observer is offset from
  // the origin, so each sight is an angles-only direction, not a radius.
  const double times[3] {-0.4, 0.15, 0.7};
  const Vector3<double> observer {0.2, -0.15, 0.05};
  CircularSights built {};
  for (const double time : times)
  {
    const Vector3<double> position {std::cos(time), std::sin(time), 0.0};
    const Vector3<double> offset {position - observer};
    const double range {offset.norm()};
    built.sights.push_back(LineOfSight{time, observer, offset * (1.0 / range)});
    built.positions.push_back(position);
    if (built.positions.size() == 1)
    {
      built.range_first = range;
    }
    built.range_last = range;
  }
  return built;
}

} // namespace

TEST(InitialOrbit, LambertQuarterCircleMatchesCircularVelocity)
{
  // Unit circular orbit in the xy plane, μ = 1, radius 1.
  // Departure (1, 0, 0), arrival (0, 1, 0): a 90° short arc flown in π/2.
  // The circular departure velocity is (0, 1, 0).
  const Vector3<double> start {1.0, 0.0, 0.0};
  const Vector3<double> finish {0.0, 1.0, 0.0};
  const Vector3<double> velocity {lambert_departure_velocity(
    start, finish, std::numbers::pi / 2.0, 1.0)};
  EXPECT_NEAR(velocity.x(), 0.0, 1.0e-8);
  EXPECT_NEAR(velocity.y(), 1.0, 1.0e-8);
  EXPECT_NEAR(velocity.z(), 0.0, 1.0e-8);
  EXPECT_GT(angular_momentum(start, velocity).z(), 0.0);
}

TEST(InitialOrbit, LambertLongWayReversesAngularMomentum)
{
  // Same two positions. The long arc is 270° and takes 3π/2.
  // Departure velocity is (0, -1, 0), so the z angular momentum changes sign.
  const Vector3<double> start {1.0, 0.0, 0.0};
  const Vector3<double> finish {0.0, 1.0, 0.0};
  const Vector3<double> short_way {lambert_departure_velocity(
    start, finish, std::numbers::pi / 2.0, 1.0, true, 0)};
  const Vector3<double> long_way {lambert_departure_velocity(
    start, finish, 3.0 * std::numbers::pi / 2.0, 1.0, false, 0)};
  EXPECT_NEAR(long_way.x(), 0.0, 1.0e-8);
  EXPECT_NEAR(long_way.y(), -1.0, 1.0e-8);
  EXPECT_NEAR(long_way.z(), 0.0, 1.0e-8);
  const double short_z {angular_momentum(start, short_way).z()};
  const double long_z {angular_momentum(start, long_way).z()};
  EXPECT_GT(short_z, 0.0);
  EXPECT_LT(long_z, 0.0);
  EXPECT_NEAR(short_z + long_z, 0.0, 1.0e-8);
}

TEST(InitialOrbit, LambertEllipticPeriapsis)
{
  // Ellipse a = 3/2, e = 1/3, μ = 1, periapsis on +x.
  // The second position is the perifocal point at eccentric anomaly 1 rad.
  const double semimajor {1.5};
  const double eccentricity {1.0 / 3.0};
  const double anomaly {1.0};
  const double mu {1.0};
  const Vector3<double> finish {
    semimajor * (std::cos(anomaly) - eccentricity),
    semimajor * std::sqrt(1.0 - eccentricity * eccentricity) * std::sin(anomaly),
    0.0};
  const double mean {anomaly - eccentricity * std::sin(anomaly)};
  const double time {mean / std::sqrt(mu / (semimajor * semimajor * semimajor))};
  const Vector3<double> start {semimajor * (1.0 - eccentricity), 0.0, 0.0};
  const Vector3<double> velocity {lambert_departure_velocity(
    start, finish, time, mu, true, 0)};
  const double periapsis_speed {std::sqrt(
    mu * (1.0 + eccentricity) / (semimajor * (1.0 - eccentricity)))};
  EXPECT_NEAR(velocity.x(), 0.0, 1.0e-8);
  EXPECT_NEAR(velocity.y(), periapsis_speed, 1.0e-8);
  EXPECT_NEAR(velocity.z(), 0.0, 1.0e-8);
}

TEST(InitialOrbit, LambertRejectsZeroTimeAndIdenticalPositions)
{
  const Vector3<double> start {1.0, 0.0, 0.0};
  const Vector3<double> finish {0.0, 1.0, 0.0};
  EXPECT_THROW(
    lambert_departure_velocity(start, finish, 0.0, 1.0),
    std::invalid_argument);
  EXPECT_THROW(
    lambert_departure_velocity(start, start, std::numbers::pi / 2.0, 1.0),
    std::invalid_argument);
}

TEST(InitialOrbit, HerrickGibbsTwentyDegreeCircularArc)
{
  // Unit circular orbit, μ = 1, r = 1, true anomalies -20°, 0°, and +20°.
  // The four-term truncation leaves an O(Δθ^4) error of about 2.87e-4.
  const double angle {20.0 * std::numbers::pi / 180.0};
  const Vector3<double> first {std::cos(angle), -std::sin(angle), 0.0};
  const Vector3<double> middle {1.0, 0.0, 0.0};
  const Vector3<double> third {std::cos(angle), std::sin(angle), 0.0};
  const Vector3<double> velocity {herrick_gibbs_velocity(
    first, middle, third, -angle, 0.0, angle, 1.0)};
  const Vector3<double> error {velocity - Vector3<double>{0.0, 1.0, 0.0}};
  EXPECT_LT(error.norm(), 3.0e-4);
  EXPECT_NEAR(velocity.x(), 0.0, 1.0e-12);
  EXPECT_NEAR(velocity.z(), 0.0, 1.0e-12);
}

TEST(InitialOrbit, HerrickGibbsTwoDegreeArcMeetsOneEMinus6)
{
  // Same circular orbit, true anomalies -2°, 0°, and +2°. The truncation
  // is then small enough that the middle velocity matches to 1e-6.
  const double angle {2.0 * std::numbers::pi / 180.0};
  const Vector3<double> first {std::cos(angle), -std::sin(angle), 0.0};
  const Vector3<double> middle {1.0, 0.0, 0.0};
  const Vector3<double> third {std::cos(angle), std::sin(angle), 0.0};
  const Vector3<double> velocity {herrick_gibbs_velocity(
    first, middle, third, -angle, 0.0, angle, 1.0)};
  const Vector3<double> error {velocity - Vector3<double>{0.0, 1.0, 0.0}};
  EXPECT_LT(error.norm(), 1.0e-6);
}

TEST(InitialOrbit, HerrickGibbsRejectsANoncoplanarTriple)
{
  EXPECT_THROW(
    herrick_gibbs_velocity(
      Vector3<double>{1.0, 0.0, 0.0},
      Vector3<double>{0.0, 1.0, 0.0},
      Vector3<double>{0.0, 0.0, 1.0},
      0.0,
      1.0,
      2.0,
      1.0),
    std::invalid_argument);
}

TEST(InitialOrbit, GoodingRecoversTheMiddlePosition)
{
  const CircularSights orbit {circular_sights()};
  const auto propagate = [](
    const Vector3<double>& position,
    const Vector3<double>& velocity,
    const double dt) {
    return kepler_propagate(position, velocity, dt, 1.0);
  };
  const OrbitState solved {gooding(
    orbit.sights[0],
    orbit.sights[1],
    orbit.sights[2],
    orbit.range_first * 1.15,
    orbit.range_last * 0.85,
    1.0,
    propagate)};
  EXPECT_LT((solved.position - orbit.positions[1]).norm(), 1.0e-8);
}

TEST(InitialOrbit, ModifiedGoodingRecoversTheMiddlePosition)
{
  const CircularSights orbit {circular_sights()};
  const auto propagate = [](
    const Vector3<double>& position,
    const Vector3<double>& velocity,
    const double dt) {
    return kepler_propagate(position, velocity, dt, 1.0);
  };
  const OrbitState solved {modified_gooding(
    orbit.sights,
    orbit.range_first * 1.15,
    orbit.range_last * 0.85,
    1.0,
    propagate)};
  EXPECT_LT((solved.position - orbit.positions[1]).norm(), 1.0e-8);
}
