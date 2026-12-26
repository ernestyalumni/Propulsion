//------------------------------------------------------------------------------
/// \file AscentGuidance_tests.cpp
/// \brief Tests of Flight/Guidance/Ascent that follow from
///   documents/derivations/AscentGuidance.md by another route than the Rust
///   tests take.
///
/// The optimal burn in uniform gravity in closed form, a gravity turn in the
/// equations of a rotating frame, thrust moments out of a flown trajectory, a
/// minimum that is defined by a minimization, orbits judged by coasting along
/// them, angular velocities judged by integrating them.
///
/// Masses, thrusts and states are round numbers chosen for the tests, near
/// public readings of Starship flights. They are not data of the vehicle.
//------------------------------------------------------------------------------
#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Planet.h"
#include "Flight/Guidance/Ascent/AtmosphericAscent.h"
#include "Flight/Guidance/Ascent/EigenaxisSlew.h"
#include "Flight/Guidance/Ascent/LaunchAzimuth.h"
#include "Flight/Guidance/Ascent/OrbitInsertion.h"
#include "Flight/Guidance/Ascent/Steering.h"
#include "Flight/Guidance/Ascent/ThrottleLimits.h"
#include "Flight/Guidance/Ascent/ThrustProfile.h"
#include "Flight/Guidance/EngineCapability.h"
#include "Flight/Guidance/NavigationState.h"
#include "Numerical/ODE/StateVector.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace Algebra::FixedSize;
using namespace Flight::Guidance;
using namespace Flight::Guidance::Ascent;
using Atmosphere::Planet;
using Atmosphere::gravitational_acceleration;
using Atmosphere::surface_frame_velocity;
using Dynamics::AttitudeControl::AttitudeCommand;

namespace GoogleUnitTests
{
namespace Flight
{

// A CUDA kernel takes all of these by value.
static_assert(std::is_trivially_copyable_v<LaunchAzimuths<float>>);
static_assert(std::is_trivially_copyable_v<LinearTangent<float>>);
static_assert(std::is_trivially_copyable_v<AscentProgram<float>>);
static_assert(std::is_trivially_copyable_v<AscentUpdate<float>>);
static_assert(std::is_trivially_copyable_v<ThrustProfile<float>>);
static_assert(std::is_trivially_copyable_v<InsertionTarget<float>>);
static_assert(std::is_trivially_copyable_v<InsertionSettings<float>>);
static_assert(std::is_trivially_copyable_v<InsertionUpdate<float>>);
static_assert(std::is_trivially_copyable_v<EigenaxisSlew<float>>);

namespace
{

constexpr double pi {std::numbers::pi};
constexpr double degree {pi / 180.0};

double distance(const Vector3<double>& a, const Vector3<double>& b)
{
  return norm(subtract(a, b));
}

double angle_between(const Vector3<double>& a, const Vector3<double>& b)
{
  return std::atan2(norm(cross(a, b)), dot(a, b));
}

/// rad, the turn from one attitude to another; q and -q are one attitude.
double turn_between(const Quaternion<double>& a, const Quaternion<double>& b)
{
  const Quaternion<double> turn {hamilton_product(conjugate(a), b)};
  return 2.0 * std::atan2(
    norm(Vector3<double> {{turn[1], turn[2], turn[3]}}), std::abs(turn[0]));
}

/// A sphere without J2, so that a flight can be checked with Kepler's orbits.
Planet<double> round_planet(const double rotation_rate)
{
  return Planet<double>::create(
    3.986004415e14, 6378137.0, 0.0, 0.0, rotation_rate, 9.80665);
}

/// A sphere so large that gravity is uniform over a flight.
Planet<double> flat_planet(const double radius, const double gravity)
{
  return Planet<double>::create(
    gravity * radius * radius, radius, 0.0, 0.0, 0.0, gravity);
}

EngineCapability<double> six_engines()
{
  return make_engine_capability(14.7e6, 0.0, 14.7e6 / 3560.0, 0.4, 1.0);
}

NavigationState<double> navigation_at(
  const double time,
  const PointMassState<double>& state,
  const double mass)
{
  NavigationState<double> navigation {};
  navigation.time = time;
  navigation.position = state.position;
  navigation.velocity = state.velocity;
  navigation.quaternion = identity_quaternion<double>();
  navigation.mass = mass;
  return navigation;
}

/// Position, velocity and mass.
struct FlightState
{
  PointMassState<double> motion;
  double mass;

  FlightState add_scaled(const double factor, const FlightState& other) const
  {
    return FlightState {
      motion.add_scaled(factor, other.motion), mass + factor * other.mass};
  }
};

/// Thrust along a direction that turns at a constant rate, with gravity.
FlightState fly_powered(
  const Planet<double>& planet,
  const EngineCapability<double>& engines,
  const FlightState& start,
  const Vector3<double>& direction,
  const Vector3<double>& direction_rate,
  const std::function<double(double)>& throttle_for_mass,
  const double duration,
  const int steps)
{
  const auto rate = [&](const double t, const FlightState& y)
  {
    Vector3<double> u {add_scaled(direction, t, direction_rate)};
    u = scale(u, 1.0 / norm(u));
    const double throttle {throttle_for_mass(y.mass)};
    return FlightState {
      PointMassState<double> {
        y.motion.velocity,
        add_scaled(
          gravitational_acceleration(planet, y.motion.position),
          throttle * engines.vacuum_thrust / y.mass,
          u)},
      -throttle * engines.mass_flow};
  };
  FlightState state {start};
  const double h {duration / steps};
  for (int n {0}; n < steps; ++n)
  {
    state = Numerical::ODE::runge_kutta_4_step_state(rate, n * h, state, h);
  }
  return state;
}

/// A whole insertion, one call per period, the engines stopped at the time of
/// the cut-off.
struct Insertion
{
  FlightState end;
  double cutoff_time;
  InsertionCommand<double> first;
};

Insertion fly_insertion(
  const Planet<double>& planet,
  const EngineCapability<double>& engines,
  const InsertionTarget<double>& target,
  const InsertionSettings<double>& settings,
  FlightState state,
  const double period)
{
  InsertionMemory<double> memory {InsertionMemory<double>::start()};
  Insertion flight {state, 0.0, {}};
  for (int n {0}; n < 5000; ++n)
  {
    const double time {n * period};
    const InsertionUpdate<double> update {orbit_insertion(
      target,
      settings,
      engines,
      planet,
      navigation_at(time, state.motion, state.mass),
      memory)};
    memory = update.memory;
    if (n == 0)
    {
      flight.first = update.command;
    }
    if (!update.command.engine_on)
    {
      break;
    }
    const double left {std::min(period, memory.cutoff_time - time)};
    state = fly_powered(
      planet,
      engines,
      state,
      update.command.direction,
      update.command.direction_rate,
      [&](const double) { return update.command.throttle; },
      left,
      10);
    if (left < period)
    {
      break;
    }
  }
  flight.end = state;
  flight.cutoff_time = memory.cutoff_time;
  return flight;
}

/// m from the centre, where a coast without thrust next passes an apsis.
double next_apsis(
  const Planet<double>& planet,
  PointMassState<double> state,
  const double step)
{
  const auto coast = [&](const double, const PointMassState<double>& y)
  {
    return PointMassState<double> {
      y.velocity, gravitational_acceleration(planet, y.position)};
  };
  // Leave the apsis at which the burn ended.
  double height_rate {0.0};
  for (int n {0}; n < 100000; ++n)
  {
    const PointMassState<double> next {
      Numerical::ODE::runge_kutta_4_step_state(coast, 0.0, state, step)};
    const double next_rate {dot(next.position, next.velocity)};
    if (n > 100 && height_rate * next_rate <= 0.0)
    {
      return norm(next.position);
    }
    height_rate = next_rate;
    state = next;
  }
  return 0.0;
}

} // namespace

//------------------------------------------------------------------------------
// Launch azimuth
//------------------------------------------------------------------------------

/// The velocity on the ground plus the velocity to add, both put together from
/// angles, is an orbital velocity. A great circle through the site in its
/// direction climbs to the latitude that the inclination allows and no higher.
TEST(AscentGuidanceTests, TheLaunchLeadsToAGreatCircleOfTheInclination)
{
  const double orbital_speed {7780.0};
  for (const Planet<double>& planet :
    {Planet<double>::earth(), Planet<double>::mars()})
  {
    for (const double latitude : {-60.0, -5.2, 0.0, 28.5, 45.9})
    {
      for (const double inclination : {61.0, 90.0, 97.8, 118.0})
      {
        const double longitude {0.7};
        const Vector3<double> site {Atmosphere::position_from_geodetic(
          planet,
          Atmosphere::GeodeticPosition<double> {
            latitude * degree, longitude, 0.0})};
        const LaunchAzimuths<double> azimuths {launch_azimuths(
          planet, site, orbital_speed, inclination * degree)};
        ASSERT_EQ(azimuths.count, 2);
        EXPECT_NEAR(
          azimuths.solutions[0].inertial_azimuth +
            azimuths.solutions[1].inertial_azimuth,
          azimuths.solutions[0].inertial_azimuth > pi ? 3.0 * pi : pi,
          1.0e-14);
        for (const LaunchAzimuth<double>& launch : azimuths.solutions)
        {
          const double geocentric {
            std::asin(site[2] / norm(site))};
          const Vector3<double> east {{
            -std::sin(longitude), std::cos(longitude), 0.0}};
          const Vector3<double> north {{
            -std::sin(geocentric) * std::cos(longitude),
            -std::sin(geocentric) * std::sin(longitude),
            std::cos(geocentric)}};
          const double eastward {
            launch.relative_speed * std::sin(launch.relative_azimuth) +
              planet.rotation_rate * norm(site) * std::cos(geocentric)};
          const double northward {
            launch.relative_speed * std::cos(launch.relative_azimuth)};
          EXPECT_NEAR(std::hypot(eastward, northward), orbital_speed, 1.0e-9);
          EXPECT_NEAR(
            std::remainder(
              std::atan2(eastward, northward) - launch.inertial_azimuth,
              2.0 * pi),
            0.0,
            1.0e-13);

          const Vector3<double> velocity {
            add_scaled(scale(east, eastward), northward, north)};
          const Vector3<double> up {scale(site, 1.0 / norm(site))};
          const Vector3<double> ahead {scale(velocity, 1.0 / orbital_speed)};
          double highest {-1.0};
          for (int k {0}; k < 20000; ++k)
          {
            const double u {2.0 * pi * k / 20000.0};
            highest = std::max(
              highest, up[2] * std::cos(u) + ahead[2] * std::sin(u));
          }
          const double limit {std::sin(
            std::min(inclination, 180.0 - inclination) * degree)};
          EXPECT_NEAR(highest, limit, 1.0e-7);
          // Prograde or not: the longitude grows, or falls.
          if (inclination != 90.0)
          {
            EXPECT_EQ(eastward > 0.0, inclination < 90.0);
          }
          EXPECT_LT(distance(launch.orbit_normal, cross(up, ahead)), 1.0e-13);
        }
        EXPECT_GT(std::cos(azimuths.solutions[0].inertial_azimuth), 0.0);
        EXPECT_LT(std::cos(azimuths.solutions[1].inertial_azimuth), 0.0);
      }
    }
  }
}

TEST(AscentGuidanceTests, NoGreatCircleIsFlatterThanTheLatitude)
{
  const Planet<double> planet {round_planet(7.29e-5)};
  const double latitude {28.5 * degree};
  const Vector3<double> site {{
    6378137.0 * std::cos(latitude), 0.0, 6378137.0 * std::sin(latitude)}};
  const auto count = [&](const double inclination)
  {
    return launch_azimuths(planet, site, 7780.0, inclination).count;
  };
  EXPECT_EQ(count(latitude - 1.0e-9), 0);
  EXPECT_EQ(count(latitude), 1);
  EXPECT_EQ(count(latitude + 1.0e-9), 2);
  EXPECT_EQ(count(pi - latitude + 1.0e-9), 0);
  EXPECT_EQ(count(pi - latitude), 1);
  EXPECT_EQ(count(pi - latitude - 1.0e-9), 2);
  // A pole has no east.
  EXPECT_EQ(
    launch_azimuths(
      planet, Vector3<double> {{0.0, 0.0, 6.4e6}}, 7780.0, 0.5 * pi).count,
    0);
}

//------------------------------------------------------------------------------
// Steering
//------------------------------------------------------------------------------

/// Integrating the angular velocity from the first attitude arrives at the last
/// one. The direction leaves the plane, so that all three rates matter.
TEST(AscentGuidanceTests, TheAngularVelocityIntegratesToTheAttitude)
{
  const Vector3<double> normal {{0.0, 0.6, 0.8}};
  const LinearTangent<double> steering {
    scale(Vector3<double> {{0.3, 0.8, -0.6}}, 1.0 / std::sqrt(1.09)),
    Vector3<double> {{0.012, -0.004, 0.009}},
    20.0};
  const auto command = [&](const double t)
  {
    const DirectionAndRate<double> now {steering.direction_and_rate(t)};
    return attitude_along(now.direction, now.rate, normal);
  };

  // The quaternion as four numbers with the vector space of the RK4 step.
  struct Attitude
  {
    Quaternion<double> q;
    Attitude add_scaled(const double factor, const Attitude& other) const
    {
      Attitude sum {q};
      for (int i {0}; i < 4; ++i)
      {
        sum.q[i] += factor * other.q[i];
      }
      return sum;
    }
  };
  const auto rate = [&](const double t, const Attitude& y)
  {
    return Attitude {
      quaternion_derivative(y.q, command(t).angular_velocity)};
  };
  Attitude y {command(0.0).quaternion};
  const double h {0.05};
  for (int n {0}; n < 1600; ++n)
  {
    y = Numerical::ODE::runge_kutta_4_step_state(rate, n * h, y, h);
  }
  const AttitudeCommand<double> last {command(80.0)};
  EXPECT_LT(turn_between(normalized_quaternion(y.q), last.quaternion), 1.0e-9);
  // It turned a good way, and not in one plane.
  EXPECT_GT(turn_between(command(0.0).quaternion, last.quaternion), 0.7);
  EXPECT_GT(std::abs(last.angular_velocity[0]), 1.0e-4);
}

/// With a slope across the vector the direction turns by atan(|slope| t) from
/// the reference time, a quarter turn at most, at the rate
/// |slope| / (1 + (|slope| t)^2).
TEST(AscentGuidanceTests, ALinearTangentTurnsByAnArctangent)
{
  const double slope {0.004};
  const LinearTangent<double> steering {
    Vector3<double> {{0.6, 0.0, 0.8}},
    Vector3<double> {{0.8 * slope, 0.0, -0.6 * slope}},
    100.0};
  for (const double t : {-1.0e9, -50.0, 100.0, 101.0, 380.0, 1.0e9})
  {
    const double x {slope * (t - 100.0)};
    const DirectionAndRate<double> now {steering.direction_and_rate(t)};
    EXPECT_NEAR(
      angle_between(steering.vector, now.direction),
      std::abs(std::atan(x)),
      1.0e-14);
    EXPECT_NEAR(norm(now.rate), slope / (1.0 + x * x), 1.0e-15);
    EXPECT_NEAR(dot(now.rate, now.direction), 0.0, 1.0e-17);
  }
}

//------------------------------------------------------------------------------
// Throttle
//------------------------------------------------------------------------------

/// Eq. (6.5) is the least value of t a + (1 - t) b - w t (1 - t) for t between
/// 0 and 1: the parabola pulls a mean of the two numbers below both.
TEST(AscentGuidanceTests, TheSmoothMinimumIsAMinimum)
{
  const double width {0.05};
  for (const double a : {0.4, 0.71, 0.75, 0.76, 1.3})
  {
    for (const double b : {0.7, 0.74, 0.8, 9.0})
    {
      double least {std::numeric_limits<double>::infinity()};
      for (int k {0}; k <= 100000; ++k)
      {
        const double t {k / 100000.0};
        least = std::min(
          least, t * a + (1.0 - t) * b - width * t * (1.0 - t));
      }
      // The grid misses the least value by at most w dt^2 / 4.
      EXPECT_NEAR(smooth_minimum(a, b, width), least, 2.0e-12);
      EXPECT_EQ(smooth_minimum(a, b, width), smooth_minimum(b, a, width));
    }
  }
}

/// Straight up through an exponential atmosphere without drag. The vehicle can
/// throttle down far enough, so q <= q_m is a set the motion does not leave,
/// Eq. (6.2), while full thrust would take it far beyond the limit.
TEST(AscentGuidanceTests, TheDynamicPressureStaysBelowItsLimit)
{
  const EngineCapability<double> engines {
    make_engine_capability(80.0e6, 0.0, 80.0e6 / 3400.0, 0.4, 1.0)};
  const LoadLimits<double> limits {
    LoadLimits<double>::create(18.0e3, 4.0e3, 1.0e3, 0.02)};
  const auto greatest_pressure = [&](const bool limited)
  {
    double height {0.0};
    double speed {0.0};
    double mass {5.0e6};
    double greatest {0.0};
    double least_throttle {1.0};
    const double h {0.01};
    for (int n {0}; n < 12000; ++n)
    {
      const double density {1.225 * std::exp(-height / 7200.0)};
      const double q {0.5 * density * speed * speed};
      greatest = std::max(greatest, q);
      const double throttle {
        limited ?
          limited_throttle(limits, engines, mass, 0.0, q).throttle : 1.0};
      least_throttle = std::min(least_throttle, throttle);
      speed += h * (engines.thrust(throttle, 0.0) / mass - 9.81);
      height += h * speed;
      mass -= h * throttle * engines.mass_flow;
    }
    if (limited)
    {
      EXPECT_LT(least_throttle, 0.9);
      EXPECT_GE(least_throttle, 0.4);
    }
    return greatest;
  };
  EXPECT_GT(greatest_pressure(false), 28.0e3);
  EXPECT_LT(greatest_pressure(true), 18.0e3);
  EXPECT_GT(greatest_pressure(true), 14.0e3);
}

/// Thrust over mass, with the pressure of the air on the nozzles taken off,
/// comes out at the limit, and the report says when it cannot.
TEST(AscentGuidanceTests, TheThrottleHoldsThrustOverMass)
{
  const EngineCapability<double> engines {
    make_engine_capability(14.7e6, 30.0, 14.7e6 / 3560.0, 0.4, 1.0)};
  const LoadLimits<double> limits {
    LoadLimits<double>::create(30.0e3, 5.0e3, 30.0, 0.02)};
  for (const double pressure : {0.0, 2.0e4})
  {
    for (const double mass : {2.3e5, 3.0e5, 4.2e5})
    {
      const ThrottleCommand<double> command {
        limited_throttle(limits, engines, mass, pressure, 0.0)};
      EXPECT_NEAR(
        engines.thrust(command.throttle, pressure) / mass, 30.0, 1.0e-12);
      EXPECT_TRUE(command.acceleration_limit_holds);
    }
    const double lightest {
      (0.4 * 14.7e6 - 30.0 * pressure) / limits.largest_acceleration};
    EXPECT_FALSE(limited_throttle(
      limits, engines, 0.999 * lightest, pressure, 0.0)
        .acceleration_limit_holds);
    EXPECT_EQ(limited_throttle(
      limits, engines, 0.999 * lightest, pressure, 0.0).throttle, 0.4);
    EXPECT_TRUE(limited_throttle(
      limits, engines, 1.001 * lightest, pressure, 0.0)
        .acceleration_limit_holds);
  }
}

//------------------------------------------------------------------------------
// Atmospheric ascent
//------------------------------------------------------------------------------

namespace
{

/// v, psi, r, longitude, m of a flight eastward in the plane of the equator, in
/// the frame that turns with the planet.
struct TurningFrame
{
  double x[5];

  TurningFrame add_scaled(const double factor, const TurningFrame& other) const
  {
    TurningFrame sum {*this};
    for (int i {0}; i < 5; ++i)
    {
      sum.x[i] += factor * other.x[i];
    }
    return sum;
  }
};

} // namespace

/// The law flown in inertial components against the gravity turn written in the
/// frame of the planet, where Coriolis and centrifugal acceleration appear and
/// the vertical turns:
///
///   v' = T / m - (g - Omega^2 r) cos psi,
///   v psi' = (g - Omega^2 r - v^2 / r) sin psi - 2 Omega v.
///
/// The planet turns almost three times as fast as the Earth, to make a wrong
/// number of Omega x v visible.
TEST(AscentGuidanceTests, AGravityTurnIsTheOneOfTheRotatingFrame)
{
  const double rotation {2.0e-4};
  const Planet<double> planet {round_planet(rotation)};
  const double mu {planet.gravitational_parameter};
  const double radius {planet.equatorial_radius};
  const EngineCapability<double> engines {
    make_engine_capability(80.0e6, 0.0, 80.0e6 / 3400.0, 0.4, 1.0)};
  const AscentProgram<double> program {AscentProgram<double>::create(
    0.5 * pi,
    100.0,
    0.02,
    PitchProgram<double>::gravity_turn(10.0 * degree),
    LoadLimits<double>::create(1.0e9, 1.0, 1.0e6, 0.01))};

  FlightState state {
    PointMassState<double> {
      Vector3<double> {{radius, 0.0, 0.0}},
      Vector3<double> {{0.0, rotation * radius, 0.0}}},
    5.0e6};
  AscentMemory<double> memory {AscentMemory<double>::on_the_pad(0.0)};
  TurningFrame reference {};
  double time_of_turn {-1.0};
  double worst_speed {0.0};
  double worst_angle {0.0};
  double worst_height {0.0};
  const double period {0.1};
  for (int n {0}; n < 1100; ++n)
  {
    const double time {n * period};
    NavigationState<double> navigation {
      navigation_at(time, state.motion, state.mass)};
    navigation.air_relative_velocity = subtract(
      state.motion.velocity,
      surface_frame_velocity(planet, state.motion.position));
    const AscentUpdate<double> update {
      atmospheric_ascent(program, engines, planet, navigation, memory)};
    memory = update.memory;
    EXPECT_EQ(update.command.throttle.throttle, 1.0);

    const Vector3<double>& v {navigation.air_relative_velocity};
    const Vector3<double> up {
      scale(state.motion.position, 1.0 / norm(state.motion.position))};
    const Vector3<double> east {{-up[1], up[0], 0.0}};
    const double psi {std::atan2(dot(v, east), dot(v, up))};
    if (memory.phase == AscentPhase::GravityTurn && time_of_turn < 0.0 &&
      angle_between(update.command.direction, v) < 1.0e-12)
    {
      time_of_turn = time;
      reference = TurningFrame {{
        norm(v), psi, norm(state.motion.position), 0.0, state.mass}};
    }
    if (time_of_turn >= 0.0)
    {
      worst_speed =
        std::max(worst_speed, std::abs(norm(v) - reference.x[0]));
      worst_angle = std::max(worst_angle, std::abs(psi - reference.x[1]));
      worst_height = std::max(
        worst_height,
        std::abs(norm(state.motion.position) - reference.x[2]));
      const auto rate = [&](const double, const TurningFrame& y)
      {
        const double r {y.x[2]};
        const double weight {mu / (r * r) - rotation * rotation * r};
        return TurningFrame {{
          engines.vacuum_thrust / y.x[4] - weight * std::cos(y.x[1]),
          (weight - y.x[0] * y.x[0] / r) * std::sin(y.x[1]) / y.x[0] -
            2.0 * rotation,
          y.x[0] * std::cos(y.x[1]),
          y.x[0] * std::sin(y.x[1]) / r,
          -engines.mass_flow}};
      };
      reference = Numerical::ODE::runge_kutta_4_step_state(
        rate, 0.0, reference, period);
    }
    state = fly_powered(
      planet,
      engines,
      state,
      update.command.direction,
      update.command.direction_rate,
      [](const double) { return 1.0; },
      period,
      4);
  }
  EXPECT_GT(time_of_turn, 10.0);
  EXPECT_LT(time_of_turn, 60.0);
  EXPECT_LT(worst_speed, 2.0e-3);
  EXPECT_LT(worst_angle, 1.0e-6);
  EXPECT_LT(worst_height, 0.05);
}

/// Every phase of the law on the ground of a planet at rest, where up, east and
/// north are the axes of a drawing.
TEST(AscentGuidanceTests, EachPhasePointsWhereItsNameSays)
{
  const Planet<double> planet {round_planet(0.0)};
  const EngineCapability<double> engines {six_engines()};
  const LoadLimits<double> limits {
    LoadLimits<double>::create(30.0e3, 5.0e3, 40.0, 0.02)};
  const double azimuth {30.0 * degree};
  const double kick {8.0 * degree};
  const Vector3<double> up {{1.0, 0.0, 0.0}};
  const Vector3<double> downrange {{0.0, std::sin(azimuth), std::cos(azimuth)}};
  const auto tilted = [&](const double angle)
  {
    return add_scaled(scale(up, std::cos(angle)), std::sin(angle), downrange);
  };
  const auto call = [&](
    const PitchProgram<double>& pitch,
    const Vector3<double>& air_relative_velocity,
    const double time,
    const AscentMemory<double>& memory)
  {
    NavigationState<double> navigation {};
    navigation.time = time;
    navigation.position = Vector3<double> {{6.4e6, 0.0, 0.0}};
    navigation.air_relative_velocity = air_relative_velocity;
    navigation.velocity = air_relative_velocity;
    navigation.mass = 1.0e6;
    return atmospheric_ascent(
      AscentProgram<double>::create(azimuth, 80.0, 0.03, pitch, limits),
      engines,
      planet,
      navigation,
      memory);
  };
  const PitchProgram<double> turn {PitchProgram<double>::gravity_turn(kick)};
  const AscentMemory<double> pad {AscentMemory<double>::on_the_pad(5.0)};

  // Standing still, and just before the speed of the pitch-over.
  for (const double speed : {0.0, 79.9})
  {
    const AscentUpdate<double> rise {call(turn, scale(up, speed), 6.0, pad)};
    EXPECT_EQ(rise.memory.phase, AscentPhase::VerticalRise);
    EXPECT_LT(distance(rise.command.direction, up), 1.0e-15);
    EXPECT_EQ(norm(rise.command.direction_rate), 0.0);
    // The shield looks downrange.
    const Matrix3<double> axes {
      rotation_matrix(rise.command.attitude.quaternion)};
    for (int i {0}; i < 3; ++i)
    {
      EXPECT_NEAR(axes[i][0], up[i], 1.0e-15);
      EXPECT_NEAR(axes[i][2], downrange[i], 1.0e-15);
    }
  }

  // The pitch-over: 0.03 rad/s for two seconds, then the kick angle.
  AscentMemory<double> memory {call(turn, scale(up, 79.9), 6.0, pad).memory};
  AscentUpdate<double> now {call(turn, scale(up, 80.0), 8.0, memory)};
  EXPECT_EQ(now.memory.phase, AscentPhase::PitchOver);
  EXPECT_LT(distance(now.command.direction, tilted(0.06)), 1.0e-14);
  EXPECT_NEAR(norm(now.command.direction_rate), 0.03, 1.0e-15);
  EXPECT_GT(dot(now.command.direction_rate, downrange), 0.0);
  // What is left after the next two seconds is less than a period's worth.
  now = call(turn, scale(up, 100.0), 10.0, now.memory);
  EXPECT_LT(distance(now.command.direction, tilted(0.12)), 1.0e-14);
  EXPECT_NEAR(
    norm(now.command.direction_rate), (kick - 0.12) / 2.0, 1.0e-14);
  now = call(turn, scale(tilted(0.5 * kick), 120.0), 12.0, now.memory);
  EXPECT_EQ(now.memory.phase, AscentPhase::PitchOver);
  EXPECT_LT(distance(now.command.direction, tilted(kick)), 1.0e-14);
  EXPECT_EQ(norm(now.command.direction_rate), 0.0);

  // The velocity has turned: thrust along it, turned by gravity at
  // (g / v) sin(psi).
  now = call(turn, scale(tilted(kick + 1.0e-3), 130.0), 14.0, now.memory);
  EXPECT_EQ(now.memory.phase, AscentPhase::GravityTurn);
  EXPECT_LT(distance(now.command.direction, tilted(kick + 1.0e-3)), 1.0e-14);
  const double gravity {planet.gravitational_parameter / (6.4e6 * 6.4e6)};
  EXPECT_NEAR(
    dot(now.command.direction_rate, tilted(kick + 1.0e-3 + 0.5 * pi)),
    gravity / 130.0 * std::sin(kick + 1.0e-3),
    1.0e-15);
  // It stays a gravity turn, whatever the velocity does next.
  const AscentUpdate<double> calm {
    call(turn, zero_vector<double>(), 15.0, now.memory)};
  EXPECT_EQ(calm.memory.phase, AscentPhase::GravityTurn);
  EXPECT_LT(distance(calm.command.direction, now.command.direction), 1.0e-15);
  EXPECT_LT(norm(calm.command.direction_rate), 1.0e-15);

  // A pitch table: the angle belongs to the speed, not to the time.
  const PitchProgram<double> table {PitchProgram<double>::from_table(
    PitchProgram<double>::PitchTable::from_knots(
      {80.0, 180.0, 380.0}, {0.0, 0.05, 0.25}))};
  now = call(table, scale(up, 80.0), 8.0, memory);
  EXPECT_EQ(now.memory.phase, AscentPhase::PitchTable);
  EXPECT_LT(distance(now.command.direction, up), 1.0e-15);
  now = call(table, scale(up, 130.0), 10.0, now.memory);
  EXPECT_LT(distance(now.command.direction, tilted(0.025)), 1.0e-15);
  EXPECT_NEAR(norm(now.command.direction_rate), 0.0125, 1.0e-14);
  now = call(table, scale(up, 280.0), 13.0, now.memory);
  EXPECT_LT(distance(now.command.direction, tilted(0.115)), 1.0e-14);
  EXPECT_NEAR(
    norm(now.command.direction_rate), (0.15 - 0.115) / 3.0, 1.0e-14);
  // The same instant again asks for no turn at an infinite rate.
  now = call(table, scale(up, 380.0), 13.0, now.memory);
  EXPECT_LT(distance(now.command.direction, tilted(0.115)), 1.0e-14);
  EXPECT_EQ(norm(now.command.direction_rate), 0.0);
}

//------------------------------------------------------------------------------
// Thrust arcs
//------------------------------------------------------------------------------

/// A body in free space that starts at rest and thrusts along one line has the
/// speed L, the place T L - J, and the place integrated over time
/// (T^2 L - 2 T J + P) / 2. Flown with the engines and the throttle, not with
/// the formulas for the acceleration.
TEST(AscentGuidanceTests, TheMomentsOfTheThrustAreThoseOfAFlight)
{
  struct Line
  {
    double x[4]; // speed, place, place over time, mass
    Line add_scaled(const double factor, const Line& other) const
    {
      Line sum {*this};
      for (int i {0}; i < 4; ++i)
      {
        sum.x[i] += factor * other.x[i];
      }
      return sum;
    }
  };
  const EngineCapability<double> engines {six_engines()};
  // Full throttle to 420 t, the limit to 168 t, the least throttle beyond.
  const double limit {35.0};
  const auto throttle = [&](const double mass)
  {
    return engines.throttle_for_thrust(mass * limit, 0.0);
  };
  const auto rate = [&](const double, const Line& y)
  {
    return Line {{
      throttle(y.x[3]) * engines.vacuum_thrust / y.x[3],
      y.x[0],
      y.x[1],
      -throttle(y.x[3]) * engines.mass_flow}};
  };
  for (const double mass : {1.0e6, 3.0e5, 1.2e5})
  {
    const ThrustProfile<double> profile {
      ThrustProfile<double>::create(engines, mass, limit)};
    Line y {{0.0, 0.0, 0.0, mass}};
    const double h {0.01};
    const int steps {mass > 5.0e5 ? 27000 : (mass > 2.0e5 ? 13000 : 6000)};
    for (int n {1}; n <= steps; ++n)
    {
      y = Numerical::ODE::runge_kutta_4_step_state(rate, 0.0, y, h);
      if (n % 1000 != 0)
      {
        continue;
      }
      const double t {n * h};
      const ThrustIntegrals<double> total {profile.integrals(t)};
      const double place {t * total.velocity_change - total.first_moment};
      const double over_time {
        0.5 * (t * (t * total.velocity_change - 2.0 * total.first_moment) +
          total.second_moment)};
      EXPECT_NEAR(total.velocity_change, y.x[0], 1.0e-5 * y.x[0]);
      EXPECT_NEAR(place, y.x[1], 1.0e-5 * y.x[1]);
      EXPECT_NEAR(over_time, y.x[2], 1.0e-5 * y.x[2]);
      EXPECT_NEAR(profile.mass_after(t), y.x[3], 1.0e-5 * y.x[3]);
      EXPECT_NEAR(profile.duration_for(total.velocity_change), t, 1.0e-9 * t);
      EXPECT_NEAR(
        profile.acceleration(t),
        throttle(y.x[3]) * engines.vacuum_thrust / y.x[3],
        1.0e-4 * profile.acceleration(t));
    }
    // The flight really went through the arcs it was meant to.
    EXPECT_LT(y.x[3], 0.4 * 14.7e6 / limit);
  }
}

//------------------------------------------------------------------------------
// Insertion
//------------------------------------------------------------------------------

namespace
{

/// The least-time climb in uniform gravity g with a constant acceleration a:
/// tan(theta) = p0 - c t. With s(p) = sqrt(1 + p^2) and l(p) = asinh(p),
/// integrating a cos(theta), a sin(theta) - g and the height over dt = -dp / c,
///
///   u = (a / c) (l(p0) - l(p1)),
///   w = (a / c) (s(p0) - s(p1)) - g T,
///   y = (a / c^2) [s(p0) (p0 - p1)
///         - (p0 s(p0) + l(p0) - p1 s(p1) - l(p1)) / 2] - g T^2 / 2,
///
/// with p1 = p0 - c T.
struct UniformClimb
{
  double initial_tangent; // p0
  double tangent_rate; // c, 1/s
  double duration; // T, s

  void gains(
    const double a,
    const double g,
    double& horizontal,
    double& vertical,
    double& height) const
  {
    const double p0 {initial_tangent};
    const double p1 {p0 - tangent_rate * duration};
    const double s0 {std::sqrt(1.0 + p0 * p0)};
    const double s1 {std::sqrt(1.0 + p1 * p1)};
    const double l0 {std::asinh(p0)};
    const double l1 {std::asinh(p1)};
    const double c {tangent_rate};
    horizontal = a / c * (l0 - l1);
    vertical = a / c * (s0 - s1) - g * duration;
    height = a / (c * c) *
      (s0 * (p0 - p1) - 0.5 * (p0 * s0 + l0 - p1 * s1 - l1)) -
      0.5 * g * duration * duration;
  }
};

/// Gauss-Jordan elimination with pivots. The last column becomes the solution.
void solve_3(double (&m)[3][4])
{
  for (int i {0}; i < 3; ++i)
  {
    int pivot {i};
    for (int k {i + 1}; k < 3; ++k)
    {
      if (std::abs(m[k][i]) > std::abs(m[pivot][i]))
      {
        pivot = k;
      }
    }
    std::swap(m[i], m[pivot]);
    for (int k {0}; k < 3; ++k)
    {
      if (k == i)
      {
        continue;
      }
      const double factor {m[k][i] / m[i][i]};
      for (int j {i}; j < 4; ++j)
      {
        m[k][j] -= factor * m[i][j];
      }
    }
  }
  for (int i {0}; i < 3; ++i)
  {
    m[i][3] /= m[i][i];
  }
}

} // namespace

/// Over a flat planet with a held acceleration the assumptions of section 8 are
/// exact, and the best climb is known in closed form. The first call has to
/// find it: duration, direction and slope.
TEST(AscentGuidanceTests, OverAFlatPlanetTheInsertionIsTheOptimalClimb)
{
  const double gravity {9.0};
  const double radius {1.0e12};
  const Planet<double> planet {flat_planet(radius, gravity)};
  const double a {25.0};
  // The acceleration is held from the first instant to the last.
  const EngineCapability<double> engines {
    make_engine_capability(1.0e8, 0.0, 1.0e8 / 3560.0, 1.0e-4, 1.0)};
  const double mass {1.0e6};

  const double horizontal {6000.0};
  const double climb_rate {700.0};
  const double height {130.0e3};
  // Newton's method for (p0, c, T) with a differenced derivative.
  double unknown[3] {0.4, 0.0012, 248.0};
  const auto residual = [&](const double (&x)[3], double (&r)[3])
  {
    double u {0.0};
    double w {0.0};
    double y {0.0};
    UniformClimb {x[0], x[1], x[2]}.gains(a, gravity, u, w, y);
    r[0] = u - horizontal;
    r[1] = w + climb_rate;
    r[2] = y + climb_rate * x[2] - height;
  };
  for (int pass {0}; pass < 20; ++pass)
  {
    double r[3];
    residual(unknown, r);
    double m[3][4];
    for (int j {0}; j < 3; ++j)
    {
      double moved[3] {unknown[0], unknown[1], unknown[2]};
      const double h {1.0e-6 * std::abs(unknown[j])};
      moved[j] += h;
      double other[3];
      residual(moved, other);
      for (int i {0}; i < 3; ++i)
      {
        m[i][j] = (other[i] - r[i]) / h;
      }
    }
    for (int i {0}; i < 3; ++i)
    {
      m[i][3] = -r[i];
    }
    solve_3(m);
    for (int j {0}; j < 3; ++j)
    {
      unknown[j] += m[j][3];
    }
  }
  double r[3];
  residual(unknown, r);
  ASSERT_LT(std::abs(r[0]) + std::abs(r[1]), 1.0e-9);
  ASSERT_LT(std::abs(r[2]), 1.0e-6);

  const Vector3<double> up {{0.0, 0.0, 1.0}};
  const Vector3<double> downrange {{1.0, 0.0, 0.0}};
  const PointMassState<double> start {
    scale(up, radius),
    add_scaled(scale(up, climb_rate), 1500.0, downrange)};
  const InsertionTarget<double> target {InsertionTarget<double>::create(
    radius + height, 1500.0 + horizontal, 0.0, cross(up, downrange))};
  const InsertionUpdate<double> update {orbit_insertion(
    target,
    InsertionSettings<double>::create(a, 0.1, 10.0, 60, 2),
    engines,
    planet,
    navigation_at(0.0, start, mass),
    InsertionMemory<double>::start())};

  // The curvature of a planet of 1e12 m leaves v^2 / R = 6e-5 m/s^2.
  EXPECT_NEAR(update.command.time_to_go, unknown[2], 1.0e-3);
  EXPECT_LT(update.command.position_miss, 0.01);
  EXPECT_LT(update.command.velocity_miss, 1.0e-4);
  for (const double t : {0.0, 0.3 * unknown[2], unknown[2]})
  {
    const Vector3<double> u {update.memory.steering.direction(t)};
    EXPECT_NEAR(
      dot(u, up) / dot(u, downrange),
      unknown[0] - unknown[1] * t,
      2.0e-5);
  }
  // The rate of the angle is -c / (1 + p0^2).
  EXPECT_NEAR(
    dot(update.command.direction_rate, up) / dot(update.command.direction,
      downrange),
    -unknown[1] / (1.0 + unknown[0] * unknown[0]),
    1.0e-7);
}

/// The burn ends in an orbit whose other apsis, a coast of half a revolution
/// away, has the radius asked for, in the plane asked for.
TEST(AscentGuidanceTests, ACoastFromTheCutoffReachesTheOtherApsis)
{
  const Planet<double> planet {round_planet(7.292e-5)};
  const double r {planet.equatorial_radius};
  const EngineCapability<double> engines {six_engines()};
  // From beside the plane by 6 km and 40 m/s.
  const FlightState start {
    PointMassState<double> {
      Vector3<double> {{r + 65.0e3, 0.0, 6.0e3}},
      Vector3<double> {{845.0, 1589.0, -40.0}}},
    1.45e6};
  const Vector3<double> normal {{0.0, 0.0, 1.0}};
  const InsertionSettings<double> settings {
    InsertionSettings<double>::create(1.0e3, 0.035, 10.0, 24, 2)};
  for (const double opposite : {200.0e3, 350.0e3, 2000.0e3})
  {
    const InsertionTarget<double> target {InsertionTarget<double>::at_apsis(
      planet, r + 200.0e3, r + opposite, normal)};
    const Insertion flight {
      fly_insertion(planet, engines, target, settings, start, 1.0)};
    const PointMassState<double>& end {flight.end.motion};
    EXPECT_NEAR(norm(end.position), r + 200.0e3, 0.05);
    EXPECT_NEAR(dot(end.position, end.velocity) / norm(end.position), 0.0,
      1.0e-3);
    EXPECT_NEAR(end.position[2], 0.0, 0.05);
    EXPECT_NEAR(end.velocity[2], 0.0, 1.0e-3);
    if (opposite > 200.0e3)
    {
      EXPECT_NEAR(next_apsis(planet, end, 5.0), r + opposite, 5.0);
    }
    // The mass that was announced is the mass that is left.
    EXPECT_NEAR(
      flight.end.mass, start.mass - flight.cutoff_time * engines.mass_flow,
      1.0e-3);
  }
}

/// Of all burns that reach the orbit, the one the law finds should be the
/// shortest. Bend its direction by a parabola in time, solve again for the end
/// conditions, and the burn gets longer.
TEST(AscentGuidanceTests, BendingTheSteeringCostsTime)
{
  const Planet<double> planet {round_planet(0.0)};
  const double r {planet.equatorial_radius};
  const EngineCapability<double> engines {six_engines()};
  const Vector3<double> normal {{0.0, 0.0, 1.0}};
  const double final_radius {r + 200.0e3};
  const double final_speed {
    std::sqrt(planet.gravitational_parameter / final_radius)};
  const FlightState start {
    PointMassState<double> {
      Vector3<double> {{r + 65.0e3, 0.0, 0.0}},
      Vector3<double> {{845.0, 1589.0, 0.0}}},
    1.45e6};

  // The angle of the thrust in the plane, p0 + p1 x + bend x^2 with x = t / 300
  // s, solved for (p0, p1, T) with the bend held.
  const auto duration_with = [&](const double bend, double (&x)[3])
  {
    const auto residual = [&](const double (&p)[3], double (&miss)[3])
    {
      const auto rate = [&](const double t, const FlightState& y)
      {
        const double s {t / 300.0};
        const double angle {p[0] + p[1] * s + bend * s * s};
        return FlightState {
          PointMassState<double> {
            y.motion.velocity,
            add_scaled(
              gravitational_acceleration(planet, y.motion.position),
              engines.vacuum_thrust / y.mass,
              Vector3<double> {{std::sin(angle), std::cos(angle), 0.0}})},
          -engines.mass_flow};
      };
      FlightState y {start};
      const double h {p[2] / 200.0};
      for (int n {0}; n < 200; ++n)
      {
        y = Numerical::ODE::runge_kutta_4_step_state(rate, n * h, y, h);
      }
      miss[0] = norm(y.motion.position) - final_radius;
      miss[1] = norm(y.motion.velocity) - final_speed;
      miss[2] = dot(y.motion.position, y.motion.velocity) / final_radius;
    };
    for (int pass {0}; pass < 25; ++pass)
    {
      double miss[3];
      residual(x, miss);
      double m[3][4];
      const double steps[3] {1.0e-6, 1.0e-6, 1.0e-3};
      for (int j {0}; j < 3; ++j)
      {
        double ahead[3] {x[0], x[1], x[2]};
        double behind[3] {x[0], x[1], x[2]};
        ahead[j] += steps[j];
        behind[j] -= steps[j];
        double high[3];
        double low[3];
        residual(ahead, high);
        residual(behind, low);
        for (int i {0}; i < 3; ++i)
        {
          m[i][j] = (high[i] - low[i]) / (2.0 * steps[j]);
        }
      }
      for (int i {0}; i < 3; ++i)
      {
        m[i][3] = -miss[i];
      }
      solve_3(m);
      for (int j {0}; j < 3; ++j)
      {
        x[j] += m[j][3];
      }
    }
    double miss[3];
    residual(x, miss);
    EXPECT_LT(std::abs(miss[0]), 1.0e-3);
    EXPECT_LT(std::abs(miss[1]) + std::abs(miss[2]), 1.0e-6);
    return x[2];
  };

  const InsertionUpdate<double> update {orbit_insertion(
    InsertionTarget<double>::create(final_radius, final_speed, 0.0, normal),
    InsertionSettings<double>::create(1.0e3, 0.035, 10.0, 40, 2),
    engines,
    planet,
    navigation_at(0.0, start.motion, start.mass),
    InsertionMemory<double>::start())};
  const double law {update.command.time_to_go};

  // Start from the law's own angles, a parabola through three of them, and move
  // the bend away from there in small steps to either side.
  const auto angle_at = [&](const double t)
  {
    const Vector3<double> u {update.memory.steering.direction(t)};
    return std::atan2(u[0], u[1]);
  };
  const double bend_of_law {
    2.0 * (angle_at(300.0) - 2.0 * angle_at(150.0) + angle_at(0.0))};
  const double start_of_law[3] {
    angle_at(0.0), angle_at(300.0) - angle_at(0.0) - bend_of_law, law};
  double least {1.0e9};
  for (const double side : {-1.0, 1.0})
  {
    double x[3] {start_of_law[0], start_of_law[1], start_of_law[2]};
    double last {0.0};
    for (int k {0}; k <= 10; ++k)
    {
      last = duration_with(bend_of_law + side * 0.05 * k, x);
      least = std::min(least, last);
    }
    EXPECT_GT(last, law + 0.02);
  }
  // The best member beats the law by what the gradient of gravity costs, a few
  // milliseconds of 295 s.
  EXPECT_NEAR(law, least, 0.005);
}

/// Thrust lost during the burn, seen by guidance at the next call only.
TEST(AscentGuidanceTests, ALostEngineCostsTimeAndNotTheOrbit)
{
  const Planet<double> planet {Planet<double>::earth()};
  const double r {planet.equatorial_radius};
  const EngineCapability<double> six {six_engines()};
  const EngineCapability<double> five {make_engine_capability(
    six.vacuum_thrust * 5.0 / 6.0, 0.0, six.mass_flow * 5.0 / 6.0, 0.4, 1.0)};
  const InsertionTarget<double> target {InsertionTarget<double>::at_apsis(
    planet, r + 200.0e3, r + 200.0e3, Vector3<double> {{0.0, -0.5, 0.8}})};
  const Vector3<double> up {{1.0, 0.0, 0.0}};
  const Vector3<double> downrange {cross(target.plane_normal, up)};
  FlightState state {
    PointMassState<double> {
      scale(up, r + 65.0e3),
      add_scaled(scale(up, 845.0), 1589.0, downrange)},
    1.45e6};
  const InsertionSettings<double> settings {
    InsertionSettings<double>::create(1.0e3, 0.035, 10.0, 24, 2)};
  InsertionMemory<double> memory {InsertionMemory<double>::start()};
  double announced {0.0};
  for (int n {0}; n < 1000; ++n)
  {
    const EngineCapability<double>& engines {n < 120 ? six : five};
    const InsertionUpdate<double> update {orbit_insertion(
      target,
      settings,
      engines,
      planet,
      navigation_at(n, state.motion, state.mass),
      memory)};
    memory = update.memory;
    if (n == 119)
    {
      announced = memory.cutoff_time;
    }
    const double left {std::min(1.0, memory.cutoff_time - n)};
    if (!(left > 0.0))
    {
      break;
    }
    state = fly_powered(
      planet, engines, state, update.command.direction,
      update.command.direction_rate, [](const double) { return 1.0; },
      left, 10);
  }
  // Five engines need a fifth more time for what is left, and a little for the
  // gravity that the longer burn adds.
  EXPECT_GT(memory.cutoff_time - 120.0, 1.2 * (announced - 120.0) - 1.0);
  EXPECT_LT(memory.cutoff_time - 120.0, 1.3 * (announced - 120.0));
  EXPECT_NEAR(norm(state.motion.position), target.radius, 0.05);
  EXPECT_NEAR(norm(state.motion.velocity), target.speed, 1.0e-3);
  EXPECT_NEAR(dot(state.motion.velocity, target.plane_normal), 0.0, 1.0e-3);
  EXPECT_NEAR(dot(state.motion.position, target.plane_normal), 0.0, 0.05);
}

/// At the end the direction is frozen, and the only thing left to choose is the
/// instant of the cut-off: Newton's method on the energy lands on the zero that
/// a bisection finds.
TEST(AscentGuidanceTests, TheCutoffIsWhereTheEnergyIsReached)
{
  const Planet<double> planet {round_planet(0.0)};
  const EngineCapability<double> engines {six_engines()};
  const InsertionSettings<double> settings {
    InsertionSettings<double>::create(1.0e3, 0.035, 10.0, 24, 2)};
  const double radius {planet.equatorial_radius + 200.0e3};
  const InsertionTarget<double> target {InsertionTarget<double>::at_apsis(
    planet, radius, radius, Vector3<double> {{0.0, 0.0, 1.0}})};
  const double mass {2.5e5};
  const PointMassState<double> start {
    Vector3<double> {{radius - 90.0, 0.0, 0.0}},
    Vector3<double> {{12.0, target.speed - 330.0, 3.0}}};
  const InsertionMemory<double> frozen {
    InsertionPhase::Frozen,
    LinearTangent<double> {
      Vector3<double> {{-0.28, 0.96, 0.0}},
      Vector3<double> {{-0.002, 0.0, 0.0}},
      1000.0},
    1007.0};
  const InsertionUpdate<double> update {orbit_insertion(
    target, settings, engines, planet,
    navigation_at(1001.0, start, mass), frozen)};
  EXPECT_EQ(update.memory.phase, InsertionPhase::Frozen);
  // The steering is left alone.
  EXPECT_EQ(update.memory.steering.reference_time, 1000.0);
  EXPECT_EQ(distance(
    update.memory.steering.slope, frozen.steering.slope), 0.0);

  const auto energy_after = [&](const double duration)
  {
    FlightState y {start, mass};
    const int steps {400};
    const double h {duration / steps};
    for (int n {0}; n < steps; ++n)
    {
      const DirectionAndRate<double> u {
        frozen.steering.direction_and_rate(1001.0 + n * h)};
      y = fly_powered(
        planet, engines, y, u.direction, u.rate,
        [](const double) { return 1.0; }, h, 1);
    }
    return 0.5 * norm_squared(y.motion.velocity) -
      planet.gravitational_parameter / norm(y.motion.position);
  };
  const double wanted {
    -0.5 * planet.gravitational_parameter / target.radius};
  double low {0.0};
  double high {10.0};
  for (int pass {0}; pass < 50; ++pass)
  {
    const double middle {0.5 * (low + high)};
    (energy_after(middle) < wanted ? low : high) = middle;
  }
  EXPECT_NEAR(update.command.time_to_go, low, 2.0e-5);
  EXPECT_GT(low, 4.0);
  EXPECT_LT(low, 7.0);
  EXPECT_EQ(update.memory.cutoff_time, 1001.0 + update.command.time_to_go);
}

//------------------------------------------------------------------------------
// Slew
//------------------------------------------------------------------------------

/// No profile with |theta''| <= A, |theta'| <= W that is at rest at 0 and t_f
/// can turn faster than min(A t, W, A (t_f - t)) at any instant. The command
/// runs along that bound, so no shorter turn exists.
TEST(AscentGuidanceTests, TheSlewRunsAlongTheBoundOfItsRate)
{
  const double largest_rate {0.12};
  const double largest_acceleration {0.03};
  const Quaternion<double> from {
    normalized_quaternion(Quaternion<double> {{0.3, -0.5, 0.7, 0.2}})};
  const Vector3<double> axis {{2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0}};
  for (const double angle : {1.0e-6, 0.2, 0.47, 0.49, 2.0, pi - 1.0e-9})
  {
    const Quaternion<double> to {
      hamilton_product(from, quaternion_from_axis_angle(axis, angle))};
    const EigenaxisSlew<double> slew {EigenaxisSlew<double>::create(
      50.0, from, to, largest_rate, largest_acceleration)};
    EXPECT_NEAR(slew.angle, angle, 4.0e-15);
    const int steps {3000};
    const double h {slew.duration / steps};
    double turned {0.0};
    for (int n {0}; n < steps; ++n)
    {
      const double t {(n + 0.5) * h};
      const AttitudeCommand<double> now {slew.command(50.0 + t)};
      const double bound {std::min(
        {largest_acceleration * t,
          largest_rate,
          largest_acceleration * (slew.duration - t)})};
      EXPECT_NEAR(dot(now.angular_velocity, axis), bound, 1.0e-10);
      EXPECT_NEAR(norm(now.angular_velocity), bound, 1.0e-10);
      EXPECT_LE(
        norm(now.angular_acceleration), largest_acceleration * (1.0 + 1e-15));
      turned += 0.5 * h * bound;
      EXPECT_NEAR(
        turn_between(from, now.quaternion), turned,
        1.0e-9 + 2.0 * largest_acceleration * h * h);
      turned += 0.5 * h * bound;
    }
    EXPECT_NEAR(turned, angle, 1.0e-6 * angle);
    EXPECT_LT(turn_between(slew.command(50.0).quaternion, from), 1.0e-15);
    EXPECT_LT(
      turn_between(slew.command(50.0 + slew.duration).quaternion, to),
      1.0e-15);
    EXPECT_EQ(norm(slew.command(49.0).angular_velocity), 0.0);
    EXPECT_EQ(
      norm(slew.command(51.0 + slew.duration).angular_velocity), 0.0);
  }
}

/// A flip by 170 degrees nose up is a flip by 190 degrees nose down.
TEST(AscentGuidanceTests, TheAxisChoosesTheWayRound)
{
  const Quaternion<double> from {
    normalized_quaternion(Quaternion<double> {{0.8, 0.1, -0.4, 0.3}})};
  const Vector3<double> y {{0.0, 1.0, 0.0}};
  const Vector3<double> down {{0.0, -2.0, 0.0}};
  const Quaternion<double> to {
    hamilton_product(from, quaternion_from_axis_angle(y, 170.0 * degree))};
  const Quaternion<double> negative {{-to[0], -to[1], -to[2], -to[3]}};
  for (const Quaternion<double>& end : {to, negative})
  {
    const EigenaxisSlew<double> nose_up {
      EigenaxisSlew<double>::about(0.0, from, end, y, 0.2, 0.05)};
    const EigenaxisSlew<double> nose_down {
      EigenaxisSlew<double>::about(0.0, from, end, down, 0.2, 0.05)};
    EXPECT_NEAR(nose_up.angle, 170.0 * degree, 1.0e-14);
    EXPECT_NEAR(nose_down.angle, 190.0 * degree, 1.0e-14);
    EXPECT_NEAR(nose_up.axis[1], 1.0, 1.0e-15);
    EXPECT_NEAR(nose_down.axis[1], -1.0, 1.0e-15);
    EXPECT_NEAR(EigenaxisSlew<double>::create(
      0.0, from, end, 0.2, 0.05).angle, 170.0 * degree, 1.0e-14);
    // Halfway, the two ways are 180 degrees apart; at the end they meet.
    EXPECT_NEAR(
      turn_between(
        nose_up.command(0.5 * nose_up.duration).quaternion,
        nose_down.command(0.5 * nose_down.duration).quaternion),
      pi,
      1.0e-7);
    EXPECT_LT(
      turn_between(
        nose_down.command(nose_down.duration - 1.0e-9).quaternion, to),
      1.0e-14);
  }
}

/// Two attitudes that differ by rounding are one attitude, whichever axis is
/// named: the difference, of the size of the machine epsilon, has a random axis
/// and must not decide for a whole turn. 1000 times the rounding still counts.
TEST(AscentGuidanceTests, RoundingDoesNotTurnTheVehicleOnce)
{
  const auto check = []<typename Field>(const Field smallest)
  {
    const Field epsilon {std::numeric_limits<Field>::epsilon()};
    const Quaternion<Field> from {normalized_quaternion(Quaternion<Field> {{
      static_cast<Field>(0.8), static_cast<Field>(0.1),
      static_cast<Field>(-0.4), static_cast<Field>(0.3)}})};
    for (int i {0}; i < 3; ++i)
    {
      for (const Field sign : {Field {1}, Field {-1}})
      {
        Vector3<Field> axis {};
        axis[i] = sign;
        for (int parts {-4}; parts <= 4; ++parts)
        {
          // A turn by `parts` epsilons about the named axis.
          const Quaternion<Field> end {hamilton_product(
            from,
            quaternion_from_axis_angle(
              axis, static_cast<Field>(parts) * epsilon))};
          const auto slew = EigenaxisSlew<Field>::about(
            Field {0}, from, end, axis, Field {0.25}, Field {0.0625});
          EXPECT_LT(slew.angle, smallest);
        }
        const auto wide = EigenaxisSlew<Field>::about(
          Field {0},
          from,
          hamilton_product(
            from,
            quaternion_from_axis_angle(axis, Field {-1000} * epsilon)),
          axis,
          Field {0.25},
          Field {0.0625});
        EXPECT_GT(wide.angle, static_cast<Field>(6.28));
      }
    }
  };
  check(1.0e-14);
  check(5.0e-6F);
}

//------------------------------------------------------------------------------
// What the constructors refuse
//------------------------------------------------------------------------------

TEST(AscentGuidanceTests, SettingsOutsideTheirDomainAreRefused)
{
  const double infinity {std::numeric_limits<double>::infinity()};
  const double nan {std::numeric_limits<double>::quiet_NaN()};
  using Limits = LoadLimits<double>;
  using Pitch = PitchProgram<double>;
  using Program = AscentProgram<double>;
  using Target = InsertionTarget<double>;
  using Settings = InsertionSettings<double>;
  using Slew = EigenaxisSlew<double>;
  const auto refused = [](const auto& construct)
  {
    EXPECT_THROW(construct(), std::invalid_argument);
  };
  for (const double bad : {0.0, -1.0, infinity, nan})
  {
    refused([&] { Limits::create(bad, 1.0, 1.0, 1.0); });
    refused([&] { Limits::create(1.0, bad, 1.0, 1.0); });
    refused([&] { Limits::create(1.0, 1.0, bad, 1.0); });
    refused([&] { Limits::create(1.0, 1.0, 1.0, bad); });
  }
  refused([&] { Limits::create(1.0, 1.1, 1.0, 1.0); });
  const Limits limits {Limits::create(3.0e4, 3.0e4, 40.0, 0.02)};

  const Pitch turn {Pitch::gravity_turn(0.1)};
  EXPECT_NO_THROW(Program::create(-7.0, 1.0, 1.0, turn, limits));
  refused([&] { Program::create(nan, 1.0, 1.0, turn, limits); });
  refused([&] { Program::create(infinity, 1.0, 1.0, turn, limits); });
  refused([&] { Program::create(0.0, 0.0, 1.0, turn, limits); });
  refused([&] { Program::create(0.0, 1.0, nan, turn, limits); });
  for (const double kick : {0.0, -0.1, 0.5 * pi, nan})
  {
    refused([&]
    {
      Program::create(0.0, 1.0, 1.0, Pitch::gravity_turn(kick), limits);
    });
  }
  const auto with_angle = [&](const double angle)
  {
    return Program::create(
      0.0, 1.0, 1.0,
      Pitch::from_table(
        Pitch::PitchTable::from_knots({0.0, 1.0}, {0.0, angle})),
      limits);
  };
  EXPECT_NO_THROW(with_angle(pi));
  refused([&] { with_angle(-1.0e-9); });
  refused([&] { with_angle(3.15); });
  // An empty table, which no factory of a table returns.
  refused([&]
  {
    Program::create(0.0, 1.0, 1.0, Pitch::from_table({}), limits);
  });

  const Vector3<double> normal {{0.0, 0.0, 5.0}};
  EXPECT_EQ(Target::create(7.0e6, 7.0e3, -0.1, normal).plane_normal[2], 1.0);
  refused([&] { Target::create(0.0, 7.0e3, 0.0, normal); });
  refused([&] { Target::create(7.0e6, nan, 0.0, normal); });
  refused([&] { Target::create(7.0e6, 7.0e3, 0.5 * pi, normal); });
  refused([&] { Target::create(7.0e6, 7.0e3, nan, normal); });
  refused([&] { Target::create(7.0e6, 7.0e3, 0.0, zero_vector<double>()); });
  const Planet<double> planet {Planet<double>::earth()};
  refused([&] { Target::at_apsis(planet, 7.0e6, -7.0e6, normal); });
  refused([&] { Target::at_apsis(planet, 0.0, 7.0e6, normal); });

  refused([&] { Settings::create(0.0, 1.0, 1.0, 1, 1); });
  refused([&] { Settings::create(1.0, infinity, 1.0, 1, 1); });
  refused([&] { Settings::create(1.0, 1.0, 0.0, 1, 1); });
  refused([&] { Settings::create(1.0, 1.0, 1.0, 0, 1); });
  refused([&] { Settings::create(1.0, 1.0, 1.0, 1, 0); });

  const Quaternion<double> q {identity_quaternion<double>()};
  const Quaternion<double> none {{0.0, 0.0, 0.0, 0.0}};
  refused([&] { Slew::create(nan, q, q, 1.0, 1.0); });
  refused([&] { Slew::create(0.0, none, q, 1.0, 1.0); });
  refused([&] { Slew::create(0.0, q, none, 1.0, 1.0); });
  refused([&] { Slew::create(0.0, q, q, 0.0, 1.0); });
  refused([&] { Slew::create(0.0, q, q, 1.0, -1.0); });
  refused([&]
  {
    Slew::about(0.0, q, q, Vector3<double> {{nan, 0.0, 0.0}}, 1.0, 1.0);
  });
  // No turn: no duration, and an axis that is a unit vector all the same.
  const Slew still {Slew::create(3.0, q, q, 1.0, 1.0)};
  EXPECT_EQ(still.duration, 0.0);
  EXPECT_EQ(norm(still.axis), 1.0);
  EXPECT_EQ(turn_between(still.command(3.0).quaternion, q), 0.0);
}

} // namespace Flight
} // namespace GoogleUnitTests
