//------------------------------------------------------------------------------
/// \file DescentGuidance_tests.cpp
/// \brief Tests of Flight/Guidance/Descent that follow from
///   documents/derivations/EntryAndLandingGuidance.md by another route than the
///   Rust tests take.
///
/// A burn flown backward in time and predicted forward, an entry without air
/// judged by the equation of Kepler, glides by quadrature, the landing law as
/// the solution of a minimization, the mirror image of a flight in the plane of
/// the equator.
///
/// Masses, thrusts, areas and states are round numbers chosen for the tests.
/// They are not data of any vehicle.
//------------------------------------------------------------------------------
#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Earth.h"
#include "Atmosphere/Mars.h"
#include "Atmosphere/Planet.h"
#include "Atmosphere/PlanetaryAtmosphere.h"
#include "Flight/Guidance/AttitudeReference.h"
#include "Flight/Guidance/Descent/BellyFlop.h"
#include "Flight/Guidance/Descent/CrossflowDrag.h"
#include "Flight/Guidance/Descent/DivertReach.h"
#include "Flight/Guidance/Descent/EntryCorridor.h"
#include "Flight/Guidance/Descent/EntryGuidance.h"
#include "Flight/Guidance/Descent/EntryPrediction.h"
#include "Flight/Guidance/Descent/LandingBurn.h"
#include "Flight/Guidance/Descent/LandingGuidance.h"
#include "Flight/Guidance/Descent/LandingSite.h"
#include "Flight/Guidance/Descent/LiftAndDrag.h"
#include "Flight/Guidance/EngineCapability.h"
#include "Flight/Guidance/NavigationState.h"
#include "Numerical/ODE/StateVector.h"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace Algebra::FixedSize;
using namespace Flight::Guidance;
using namespace Flight::Guidance::Descent;
using Atmosphere::GeodeticPosition;
using Atmosphere::Planet;
using Atmosphere::PlanetaryAtmosphere;
using Atmosphere::gravitational_acceleration;
using Atmosphere::surface_frame_velocity;

namespace GoogleUnitTests
{
namespace Flight
{

// A CUDA kernel takes all of these by value.
static_assert(std::is_trivially_copyable_v<LiftAndDrag<float, 4>>);
static_assert(std::is_trivially_copyable_v<CrossflowDrag<float>>);
static_assert(std::is_trivially_copyable_v<LandingSite<float>>);
static_assert(std::is_trivially_copyable_v<SiteMotion<float>>);
static_assert(std::is_trivially_copyable_v<RelativeState<float>>);
static_assert(std::is_trivially_copyable_v<EntryLimits<float>>);
static_assert(std::is_trivially_copyable_v<EquilibriumGlide<float>>);
static_assert(std::is_trivially_copyable_v<EntryVehicle<float, 4>>);
static_assert(std::is_trivially_copyable_v<EntryMotion<float>>);
static_assert(std::is_trivially_copyable_v<EntryBounds<float>>);
static_assert(std::is_trivially_copyable_v<EntryProtection<float>>);
static_assert(std::is_trivially_copyable_v<EntryPrediction<float>>);
static_assert(std::is_trivially_copyable_v<EntryGuidance<float, 4>>);
static_assert(std::is_trivially_copyable_v<EntryMemory<float>>);
static_assert(std::is_trivially_copyable_v<EntryUpdate<float>>);
static_assert(std::is_trivially_copyable_v<BellyFlopGuidance<float>>);
static_assert(std::is_trivially_copyable_v<BellyFlopMemory<float>>);
static_assert(std::is_trivially_copyable_v<BellyFlopUpdate<float>>);
static_assert(std::is_trivially_copyable_v<LandingBurn<float>>);
static_assert(std::is_trivially_copyable_v<BurnPrediction<float>>);
static_assert(std::is_trivially_copyable_v<LandingGuidance<float>>);
static_assert(std::is_trivially_copyable_v<LandingMemory<float>>);
static_assert(std::is_trivially_copyable_v<LandingUpdate<float>>);
static_assert(std::is_trivially_copyable_v<DivertReach<float>>);

namespace
{

constexpr double pi {std::numbers::pi};
constexpr double HEATING {1.75e-4};

double distance(const Vector3<double>& a, const Vector3<double>& b)
{
  return norm(subtract(a, b));
}

/// About the polar axis, written out here.
Vector3<double> turned(const Vector3<double>& v, const double angle)
{
  return Vector3<double> {{
    std::cos(angle) * v[0] - std::sin(angle) * v[1],
    std::sin(angle) * v[0] + std::cos(angle) * v[1],
    v[2]}};
}

/// The image in the plane of the equator.
Vector3<double> mirrored(const Vector3<double>& v)
{
  return Vector3<double> {{v[0], v[1], -v[2]}};
}

/// Simpson's rule.
template <typename Function>
double integral(const Function& f, const double a, const double b)
{
  constexpr int parts {4000};
  const double h {(b - a) / parts};
  double sum {f(a) + f(b)};
  for (int i {1}; i < parts; ++i)
  {
    sum += (i % 2 == 0 ? 2.0 : 4.0) * f(a + i * h);
  }
  return sum * h / 3.0;
}

/// A navigation state in still air.
NavigationState<double> navigation_at(
  const Planet<double>& planet,
  const PlanetaryAtmosphere<double>& atmosphere,
  const double time,
  const Vector3<double>& position,
  const Vector3<double>& velocity,
  const double mass)
{
  const double altitude {
    Atmosphere::geodetic_position(planet, position).altitude};
  const Atmosphere::AtmosphereState<double> air {
    atmosphere.state_at_altitude(altitude)};
  const Vector3<double> air_velocity {
    subtract(velocity, surface_frame_velocity(planet, position))};
  const double speed {norm(air_velocity)};
  return NavigationState<double> {
    time, position, velocity, air_velocity, identity_quaternion<double>(),
    zero_vector<double>(), mass, altitude, air.pressure,
    0.5 * air.density * speed * speed, speed / air.speed_of_sound};
}

/// Of a thrust in N in vacuum, 3300 m/s of exhaust speed.
EngineCapability<double> engines(const double thrust, const double exit_area)
{
  return make_engine_capability(thrust, exit_area, thrust / 3300.0, 0.2, 1.0);
}

/// 100 t over a large sphere at rest with 9.81 m/s^2, in no air: up is x.
struct Vacuum
{
  Planet<double> planet {Planet<double>::create(
    9.81e18, 1.0e9, 0.0, 0.0, 0.0, 9.81)};
  LandingSite<double> site {
    LandingSite<double>::create(planet, GeodeticPosition<double> {})};

  /// A height in m, a speed of descent in m/s, a horizontal velocity in m/s
  /// and the site at a horizontal place in m from below the vehicle.
  RelativeState<double> relative(
    const double height,
    const double descent_speed,
    const double y_speed,
    const double z_speed,
    const double y,
    const double z) const
  {
    return RelativeState<double> {
      {{height, -y, -z}}, {{-descent_speed, y_speed, z_speed}},
      {{1.0, 0.0, 0.0}}, {{-9.81, 0.0, 0.0}}, height};
  }

  static NavigationState<double> navigation(const RelativeState<double>& r)
  {
    NavigationState<double> n {};
    n.position = r.position;
    n.velocity = r.velocity;
    // The nose, x, points up.
    n.quaternion = identity_quaternion<double>();
    n.mass = 1.0e5;
    return n;
  }

  /// 30 m/s^2 with the first engines; 18 m/s^2 with the second, when they are
  /// used.
  static LandingBurn<double> burn(const double switch_speed)
  {
    return LandingBurn<double>::create(
      engines(3.0e6, 0.0), engines(switch_speed > 0.0 ? 1.8e6 : 3.0e6, 0.0),
      switch_speed, 0.7, 0.8, 0.0, 0.0,
      CrossflowDrag<double>::create(0.0, 0.0), 0.0, 1.0);
  }
};

/// A point mass that a test integrates itself.
struct Body
{
  Vector3<double> position;
  Vector3<double> velocity;
  double mass;

  Body add_scaled(const double factor, const Body& d) const
  {
    return Body {
      Algebra::FixedSize::add_scaled(position, factor, d.position),
      Algebra::FixedSize::add_scaled(velocity, factor, d.velocity),
      mass + factor * d.mass};
  }
};

EntryProtection<double> without_limits()
{
  return EntryProtection<double> {
    EntryLimits<double>::create(1.0e12, 1.0e12, 1.0e12, 4.5, HEATING), -1.0e9,
    15.0, 1.0};
}

EntryVehicle<double, 4> entry_vehicle(const double lift, const double drag)
{
  return EntryVehicle<double, 4>::create(
    LiftAndDrag<double, 4>::create({1.0, 30.0}, {lift, lift}, {drag, drag}),
    4.5, HEATING);
}

} // namespace

//------------------------------------------------------------------------------
/// In axes fixed in the planet the site stands still, so the velocity over the
/// ground is the rate of the planet-fixed position: section 2.
//------------------------------------------------------------------------------
TEST(DescentGuidance, RelativeVelocityIsTheRateOfThePlanetFixedPosition)
{
  for (const Planet<double>& planet : {Planet<double>::earth(),
    Planet<double>::mars()})
  {
    const LandingSite<double> site {LandingSite<double>::create(
      planet, GeodeticPosition<double> {0.4, -1.1, 300.0})};
    const Vector3<double> position {{3.0e6, -5.0e6, 2.6e6}};
    const Vector3<double> velocity {{-400.0, 250.0, 700.0}};
    const double time {7000.0};
    const auto fixed = [&](const double h)
    {
      return turned(
        add_scaled(position, h, velocity), -planet.rotation_rate * (time + h));
    };
    const double h {0.01};
    const Vector3<double> rate {turned(
      scale(subtract(fixed(h), fixed(-h)), 0.5 / h),
      planet.rotation_rate * time)};
    NavigationState<double> navigation {};
    navigation.time = time;
    navigation.position = position;
    navigation.velocity = velocity;
    const RelativeState<double> relative {
      relative_state(planet, site, navigation)};
    EXPECT_LT(distance(relative.velocity, rate), 1.0e-6);
    // The height is that above a sphere that touches the horizontal plane at the
    // site and has the distance of the site from the centre as its radius. It
    // turns with the planet, so the velocity over the ground gives the rate.
    const double radius {norm(site.position)};
    const auto from_centre = [&](const double at)
    {
      return subtract(
        add_scaled(position, at, velocity),
        turned(
          add_scaled(site.position, -radius, site.up),
          planet.rotation_rate * (time + at)));
    };
    EXPECT_NEAR(relative.height, norm(from_centre(0.0)) - radius, 1.0e-7);
    const auto height = [&](const double at)
    {
      NavigationState<double> then {navigation};
      then.time = time + at;
      then.position = add_scaled(position, at, velocity);
      return relative_state(planet, site, then).height;
    };
    EXPECT_NEAR(
      (height(0.1) - height(-0.1)) / 0.2,
      dot(relative.velocity, from_centre(0.0)) / norm(from_centre(0.0)),
      1.0e-5);
    // The site itself, seen at another time, is at height zero.
    navigation.position = turned(site.position, planet.rotation_rate * time);
    navigation.velocity = surface_frame_velocity(planet, navigation.position);
    const RelativeState<double> at_rest {
      relative_state(planet, site, navigation)};
    EXPECT_LT(norm(at_rest.position), 1.0e-8);
    EXPECT_LT(norm(at_rest.velocity), 1.0e-12);
    EXPECT_NEAR(at_rest.height, 0.0, 1.0e-8);
  }
}

//------------------------------------------------------------------------------
/// TR R-376 states q = K (p_s / R)^(1/2) h_s with p_s in atm. With the pressure
/// rho V^2 and the enthalpy V^2 / 2 that is (4.4).
//------------------------------------------------------------------------------
TEST(DescentGuidance, HeatFluxAgreesWithTheFormInAtmospheres)
{
  const double density {3.0e-4};
  const double speed {6200.0};
  const double nose_radius {4.5};
  const double pressure_in_atmospheres {density * speed * speed / 101325.0};
  EXPECT_NEAR(
    stagnation_point_heat_flux(
      heat_flux_coefficient(0.1113), nose_radius, density, speed) /
      (0.1113 * std::sqrt(pressure_in_atmospheres / nose_radius) *
        0.5 * speed * speed),
    1.0, 1.0e-12);
}

TEST(DescentGuidance, AtTheGreatestDensityOneLimitIsMetAndNoneBroken)
{
  int met[3] {0, 0, 0};
  std::mt19937 source {1};
  std::uniform_real_distribution<double> uniform {0.0, 1.0};
  for (int i {0}; i < 300; ++i)
  {
    const double limits[3] {
      5.0e3 + 3.0e4 * uniform(source), 1.0 + 4.0 * uniform(source),
      1.0e5 + 1.0e6 * uniform(source)};
    const double speed {500.0 + 7000.0 * uniform(source)};
    const double lift {1.5e-3};
    const double drag {3.8e-3};
    const double density {EntryLimits<double>::create(
      limits[0], limits[1], limits[2], 4.5, HEATING).greatest_density(
        speed, lift, drag)};
    const double pressure {0.5 * density * speed * speed};
    const double shares[3] {
      pressure / limits[0],
      pressure * std::hypot(lift, drag) / 9.80665 / limits[1],
      stagnation_point_heat_flux(HEATING, 4.5, density, speed) / limits[2]};
    EXPECT_NEAR(*std::max_element(shares, shares + 3), 1.0, 1.0e-12);
    ++met[std::max_element(shares, shares + 3) - shares];
  }
  EXPECT_GT(std::min({met[0], met[1], met[2]}), 20);
}

//------------------------------------------------------------------------------
/// Along a glide the speed falls at the drag, dV/dt = -q d, at the density of
/// (4.5): range, duration and heat are integrals over the speed.
//------------------------------------------------------------------------------
TEST(DescentGuidance, GlideFormulasAreIntegralsOverTheSpeed)
{
  const EquilibriumGlide<double> glide {6.44e6, 9.5, 1.1e-3, 3.8e-3};
  const auto deceleration = [&](const double speed)
  {
    return 0.5 * speed * speed * glide.drag * equilibrium_glide_density(
      speed, glide.radius, glide.gravity, glide.vertical_lift);
  };
  const double from {7300.0};
  const double to {900.0};
  EXPECT_NEAR(
    glide.range(from, to) / integral([&](const double speed)
      { return speed / deceleration(speed); }, to, from), 1.0, 1.0e-9);
  EXPECT_NEAR(
    glide.duration(from, to) / integral([&](const double speed)
      { return 1.0 / deceleration(speed); }, to, from), 1.0, 1.0e-9);
  EXPECT_NEAR(
    glide.heat_load(from, to, HEATING, 4.5) / integral([&](const double speed)
      {
        return stagnation_point_heat_flux(HEATING, 4.5,
          equilibrium_glide_density(
            speed, glide.radius, glide.gravity, glide.vertical_lift), speed) /
          deceleration(speed);
      }, to, from), 1.0, 1.0e-9);
  // In an exponential atmosphere the height follows the density.
  const double scale_height {7200.0};
  const double speed {4000.0};
  const double h {0.1};
  const auto log_density = [&](const double v)
  {
    return std::log(equilibrium_glide_density(
      v, glide.radius, glide.gravity, glide.vertical_lift));
  };
  const double climb_per_speed {-scale_height *
    (log_density(speed + h) - log_density(speed - h)) / (2.0 * h)};
  EXPECT_NEAR(
    glide.flight_path_angle(speed, scale_height) /
      (-climb_per_speed * deceleration(speed) / speed), 1.0, 1.0e-6);
}

TEST(DescentGuidance, BallisticSpeedSolvesItsDifferentialEquation)
{
  // dV/drho = -V d H / (2 sin(gamma)), from no air.
  const double angle {0.4};
  const double scale_height {7000.0};
  const double drag {4.0e-3};
  const double rate {drag * scale_height / (2.0 * std::sin(angle))};
  double speed {6000.0};
  constexpr int steps {2000};
  const double h {0.06 / steps};
  for (int i {0}; i < steps; ++i)
  {
    const double middle {speed * (1.0 - 0.5 * h * rate)};
    speed -= h * rate * middle;
  }
  EXPECT_NEAR(
    ballistic_entry_speed(6000.0, angle, 0.06, scale_height, drag), speed,
    1.0e-3);
}

//------------------------------------------------------------------------------
/// Without drag the predictor flies a conic. Its time from one radius to
/// another is that of Kepler's equation.
//------------------------------------------------------------------------------
TEST(DescentGuidance, PredictionWithoutAirIsAnOrbitOfKepler)
{
  const double mu {3.986004418e14};
  const double radius {6.378137e6};
  const Planet<double> planet {
    Planet<double>::create(mu, radius, 0.0, 0.0, 7.292115e-5, 9.80665)};
  const Vector3<double> position {{radius + 1.2e5, 0.0, 0.0}};
  const Vector3<double> velocity {{-410.0, 6900.0, 3500.0}};
  const double floor {6.0e4};
  const EntryPrediction<double> found {
    Descent::Details::predict_entry_refined(
      planet, Atmosphere::Earth::us_standard_atmosphere_1976<double>(),
      entry_vehicle(0.0, 1.0e-15),
      EntryBounds<double>::create(10.0, floor, 1.3e5), without_limits(),
      position, velocity, 0.0, 16)};
  EXPECT_EQ(found.end, EntryEnd::FellShort);

  const double r {norm(position)};
  const double energy {0.5 * norm_squared(velocity) - mu / r};
  const double momentum {norm(cross(position, velocity))};
  const double axis {-0.5 * mu / energy};
  const double eccentricity {
    std::sqrt(1.0 - momentum * momentum / (mu * axis))};
  // On the way down the eccentric anomaly is between pi and 2 pi.
  const auto mean_anomaly = [&](const double at)
  {
    const double anomaly {
      2.0 * pi - std::acos((1.0 - at / axis) / eccentricity)};
    return anomaly - eccentricity * std::sin(anomaly);
  };
  const double time {(mean_anomaly(radius + floor) - mean_anomaly(r)) *
    std::sqrt(axis * axis * axis / mu)};
  EXPECT_NEAR(found.duration, time, 2.0e-3);
  EXPECT_NEAR(norm(found.position), radius + floor, 1.0);
  EXPECT_NEAR(
    norm(cross(found.position, found.velocity)) / momentum, 1.0, 1.0e-7);
  // The integral of Jacobi.
  EXPECT_NEAR(
    planet_relative_energy(planet, found.position, found.velocity),
    planet_relative_energy(planet, position, velocity), 10.0);
}

//------------------------------------------------------------------------------
/// A planet that turns about z looks the same in the mirror z -> -z, only right
/// and left change: the same bank angle with the other sign.
//------------------------------------------------------------------------------
TEST(DescentGuidance, EntryLawBanksTheOtherWayInTheMirror)
{
  const Planet<double> planet {Planet<double>::earth()};
  const PlanetaryAtmosphere<double> atmosphere {
    Atmosphere::Earth::us_standard_atmosphere_1976<double>()};
  using Table = Numerical::Interpolation::FixedTable<double, 4>;
  const EntryGuidance<double, 4> guidance {EntryGuidance<double, 4>::create(
    Table::from_knots({700.0, 7000.0}, {1.2, 1.05}),
    Table::from_knots({700.0, 7000.0}, {1.0e3, 5.0e4}), 0.2, 2.6,
    EntryBounds<double>::create(700.0, 1.5e4, 1.3e5),
    EntryLimits<double>::create(2.0e4, 4.0, 8.0e5, 4.5, HEATING), 20.0, 2.0e4,
    20.0)};
  const EntryVehicle<double, 4> vehicle {entry_vehicle(1.52e-3, 3.8e-3)};
  const Vector3<double> position {{6.35e6, 0.0, 1.25e6}};
  const Vector3<double> velocity {{-900.0, 7300.0, 2300.0}};
  const LandingSite<double> site {LandingSite<double>::create(
    planet, GeodeticPosition<double> {0.36, 0.55, 0.0})};
  const LandingSite<double> image {mirrored(site.position), mirrored(site.up)};

  int right {0};
  for (const double bank : {0.8, -0.8})
  {
    const EntryUpdate<double> one {entry_guidance(
      guidance, planet, atmosphere, vehicle, site,
      navigation_at(planet, atmosphere, 0.0, position, velocity, 2.0e5),
      EntryMemory<double>::start(bank, 0.0))};
    const EntryUpdate<double> other {entry_guidance(
      guidance, planet, atmosphere, vehicle, image,
      navigation_at(
        planet, atmosphere, 0.0, mirrored(position), mirrored(velocity),
        2.0e5),
      EntryMemory<double>::start(-bank, 0.0))};
    EXPECT_NEAR(one.command.bank_angle, -other.command.bank_angle, 1.0e-9);
    EXPECT_NEAR(one.command.cross_range, -other.command.cross_range, 1.0e-3);
    EXPECT_EQ(one.memory.bank_sign, -other.memory.bank_sign);
    EXPECT_GT(std::abs(one.command.bank_angle), 0.2 - 1.0e-12);
    EXPECT_LT(std::abs(one.command.bank_angle), 2.6 + 1.0e-12);
    // A site outside the corridor is on the side to which the lift points.
    if (std::abs(one.command.cross_range) > 5.0e4)
    {
      EXPECT_GT(one.command.cross_range * one.command.bank_angle, 0.0);
      ++right;
    }
    // The body flies at the commanded angles: its nose at the angle of attack
    // from the wind.
    const Vector3<double> nose {
      Descent::Details::nose_of(one.command.quaternion)};
    const Vector3<double> air {
      subtract(velocity, surface_frame_velocity(planet, position))};
    EXPECT_NEAR(
      std::acos(dot(nose, air) / norm(air)), one.command.angle_of_attack,
      1.0e-9);
  }
  EXPECT_EQ(right, 2);
}

//------------------------------------------------------------------------------
/// From the end of a burn on Mars, backward in time in inertial axes with the
/// planet turning, to where it began. The prediction must find the end again.
//------------------------------------------------------------------------------
TEST(DescentGuidance, PredictedBurnEndsWhereTheReversedOneBegan)
{
  const Planet<double> planet {Planet<double>::mars().with_level_flattening()};
  const PlanetaryAtmosphere<double> atmosphere {
    Atmosphere::Mars::reference_atmosphere<double>()};
  const LandingSite<double> site {LandingSite<double>::create(
    planet, GeodeticPosition<double> {0.6, 1.0, -800.0})};
  const EngineCapability<double> set {engines(5.0e6, 3.0)};
  const double throttle {0.75};
  const double drag_area {40.0};
  const double touchdown_speed {2.0};
  const LandingBurn<double> burn {LandingBurn<double>::create(
    set, set, 0.0, throttle, throttle, 0.0, 0.0,
    CrossflowDrag<double>::create(0.0, 0.0), drag_area, touchdown_speed)};

  const double end_time {4000.0};
  const SiteMotion<double> motion {site_motion(planet, site, end_time)};
  const Vector3<double> east {
    scale(motion.velocity, 1.0 / norm(motion.velocity))};
  const Vector3<double> end {add_scaled(
    add_scaled(motion.position, 30.0, motion.up), 12.0, east)};
  const Vector3<double> over_ground {
    add_scaled(scale(motion.up, -std::cos(0.5) * touchdown_speed),
      std::sin(0.5) * touchdown_speed, east)};
  Body body {end, add(over_ground, surface_frame_velocity(planet, end)),
    1.2e5};
  const auto motion_of = [&](const double, const Body& b)
  {
    const Vector3<double> u {
      subtract(b.velocity, surface_frame_velocity(planet, b.position))};
    const double speed {norm(u)};
    const Atmosphere::AtmosphereState<double> air {
      atmosphere.state_at_altitude(
        Atmosphere::geodetic_position(planet, b.position).altitude)};
    const double braking {(set.thrust(throttle, air.pressure) +
      0.5 * air.density * speed * speed * drag_area) / b.mass};
    return Body {
      b.velocity,
      add_scaled(
        gravitational_acceleration(planet, b.position), -braking / speed, u),
      -throttle * set.mass_flow};
  };
  const double duration {18.0};
  constexpr int steps {18000};
  for (int i {0}; i < steps; ++i)
  {
    body = Numerical::ODE::runge_kutta_4_step_state(
      motion_of, 0.0, body, -duration / steps);
  }
  const double start_time {end_time - duration};
  const NavigationState<double> navigation {navigation_at(
    planet, atmosphere, start_time, body.position, body.velocity, body.mass)};
  EXPECT_GT(navigation.mach, 1.0);

  const int refined[2] {1, 8};
  // With its 16 steps the prediction is late by 0.09 s, at 2 m/s.
  const double tolerance[2] {0.3, 1.0e-3};
  for (int k {0}; k < 2; ++k)
  {
    const BurnPrediction<double> found {
      Descent::Details::predict_landing_burn_refined(
        burn, planet, atmosphere, site, navigation,
        refined[k])};
    EXPECT_TRUE(found.stops);
    EXPECT_NEAR(found.stop_height, 30.0, tolerance[k]);
    EXPECT_NEAR(found.duration, duration, tolerance[k]);
    EXPECT_NEAR(
      found.propellant, body.mass - 1.2e5, 1.0e3 * tolerance[k]);
    // The planet carries the end back to where it was at the start.
    const Vector3<double> then {
      turned(end, -planet.rotation_rate * duration)};
    EXPECT_LT(
      distance(add(body.position, found.displacement), then), tolerance[k]);
  }
}

TEST(DescentGuidance, EnginesThatAreTooWeakDoNotStop)
{
  const Vacuum vacuum {};
  const PlanetaryAtmosphere<double> atmosphere {
    Atmosphere::Earth::us_standard_atmosphere_1976<double>()};
  const LandingBurn<double> weak {LandingBurn<double>::create(
    engines(9.0e5, 0.0), engines(9.0e5, 0.0), 0.0, 1.0, 1.0, 0.0, 0.0,
    CrossflowDrag<double>::create(0.0, 0.0), 0.0, 1.0)};
  const BurnPrediction<double> found {predict_landing_burn(
    weak, vacuum.planet, atmosphere, vacuum.site,
    navigation_at(vacuum.planet, atmosphere, 0.0,
      {{1.0e9 + 9.0e4, 0.0, 0.0}}, {{-300.0, 0.0, 0.0}}, 1.0e5))};
  EXPECT_FALSE(found.stops);
  // Then there is nothing to wait for.
  EXPECT_TRUE(landing_ignition(found, 300.0, 10.0));
  EXPECT_FALSE(landing_ignition(found, -5.0, 10.0));
}

//------------------------------------------------------------------------------
/// With the attitude that the law asks for, the force of the air at terminal
/// speed has the horizontal part that gives the commanded acceleration, wind
/// or not: (6.1) against (6.4b).
//------------------------------------------------------------------------------
TEST(DescentGuidance, BellyFlopAttitudeGivesTheCommandedAcceleration)
{
  const Vector3<double> up {{0.0, 0.0, 1.0}};
  const BellyFlopGuidance<double> guidance {
    BellyFlopGuidance<double>::create(0.4, 4.0, 0.0)};
  for (const Vector3<double>& wind : {Vector3<double> {{0.0, 0.0, 0.0}},
    Vector3<double> {{4.0, 0.0, 0.0}}, Vector3<double> {{-2.0, 5.0, 0.0}}})
  {
    const RelativeState<double> relative {
      {{0.0, 0.0, 2000.0}}, {{0.0, 0.0, -80.0}}, up, {{0.0, 0.0, -9.8}},
      2000.0};
    const Vector3<double> miss {{30.0, -12.0, 0.0}};
    NavigationState<double> navigation {};
    navigation.velocity = relative.velocity;
    navigation.air_relative_velocity = subtract(relative.velocity, wind);
    navigation.quaternion = attitude_from_nose(
      Vector3<double> {{1.0, 0.0, 0.0}}, Vector3<double> {{0.0, 0.0, -1.0}});
    BellyFlopMemory<double> memory {
      BellyFlopMemory<double>::start(navigation, up)};
    BellyFlopUpdate<double> next {};
    // Let the body turn to its heading.
    for (int i {0}; i < 3; ++i)
    {
      next = belly_flop_guidance(guidance, relative, navigation, miss, memory);
      navigation.quaternion = next.command.quaternion;
      memory = next.memory;
    }
    const Vector3<double> force {CrossflowDrag<double>::create(500.0, 0.0)
      .force(1.0, Descent::Details::nose_of(navigation.quaternion),
        navigation.air_relative_velocity)};
    const Vector3<double>& wanted {next.command.acceleration};
    // The speed is removed in one response time, the miss in four more.
    EXPECT_NEAR(wanted[0], 30.0 / 64.0, 1.0e-12);
    EXPECT_NEAR(wanted[1], -12.0 / 64.0, 1.0e-12);
    // To first order in the tilt; the wind alone would give up to 0.06.
    EXPECT_NEAR(force[0] / force[2], wanted[0] / 9.8, 4.0e-3);
    EXPECT_NEAR(force[1] / force[2], wanted[1] / 9.8, 4.0e-3);
    EXPECT_FALSE(next.command.at_greatest_tilt);
  }
}

TEST(DescentGuidance, SmallTiltFirstAcceleratesAndThenGlides)
{
  const double tilt {1.0e-3};
  // Early a uniform acceleration g theta, late the speed w theta, from the
  // place w / g seconds behind.
  EXPECT_NEAR(
    tilt_displacement(tilt, 80.0, 9.8, 0.01) / (0.5 * 9.8 * tilt * 1.0e-4),
    1.0, 1.0e-3);
  EXPECT_NEAR(
    tilt_displacement(tilt, 80.0, 9.8, 500.0) /
      (80.0 * tilt * (500.0 - 80.0 / 9.8)), 1.0, 1.0e-6);
  // At terminal speed the drag carries the weight.
  const double speed {terminal_speed(1.3e5, 9.8, 1.1, 500.0)};
  EXPECT_NEAR(
    norm(CrossflowDrag<double>::create(500.0, 40.0).force(
      1.1, {{1.0, 0.0, 0.0}}, {{0.0, 0.0, -speed}})), 1.3e5 * 9.8, 1.0e-6);
}

//------------------------------------------------------------------------------
/// Of all accelerations a(s), s the time to go, that bring the vehicle to rest
/// at the point, (8.6) minimizes the integral of a^2 / s. Its Euler equation
/// gives a = s (c + d s), and two linear conditions c and d.
//------------------------------------------------------------------------------
TEST(DescentGuidance, SidewaysDemandMinimizesAWeightedEffort)
{
  std::mt19937 source {3};
  std::uniform_real_distribution<double> uniform {-1.0, 1.0};
  for (int i {0}; i < 100; ++i)
  {
    const double time {8.0 + 6.0 * uniform(source)};
    const double x {300.0 * uniform(source)};
    const double u {50.0 * uniform(source)};
    // integral of a = -u, integral of s a = x - u T.
    const double t2 {time * time};
    const double m[2][2] {
      {t2 / 2.0, t2 * time / 3.0}, {t2 * time / 3.0, t2 * t2 / 4.0}};
    const double right[2] {-u, x - u * time};
    const double determinant {m[0][0] * m[1][1] - m[0][1] * m[1][0]};
    const double c {(right[0] * m[1][1] - m[0][1] * right[1]) / determinant};
    const double d {(m[0][0] * right[1] - m[1][0] * right[0]) / determinant};
    const Vector3<double> demand {sideways_demand(
      Vector3<double> {{x, 0.0, -2.0 * x}},
      Vector3<double> {{u, 0.0, -2.0 * u}}, time)};
    EXPECT_NEAR(demand[0], time * (c + d * time), 1.0e-9);
    EXPECT_NEAR(demand[2], -2.0 * demand[0], 1.0e-9);

    // Any other way there costs more: add a term in s^3, and what it takes in s
    // and s^2 to keep the change of speed and the place.
    const auto cost = [&](const double size)
    {
      const double r0 {-size * t2 * t2 / 4.0};
      const double r1 {-size * t2 * t2 * time / 5.0};
      const double e {(r0 * m[1][1] - m[0][1] * r1) / determinant};
      const double f {(m[0][0] * r1 - m[1][0] * r0) / determinant};
      return integral([&](const double s)
        {
          const double a {(c + e) + (d + f) * s + size * s * s};
          return s * a * a;
        }, 0.0, time);
    };
    EXPECT_GT(cost(0.02), cost(0.0));
    EXPECT_GT(cost(-0.02), cost(0.0));
  }
}

//------------------------------------------------------------------------------
/// The braking on the way to the aim point is a parabola in the share of the
/// time, with its top at (n + k)^2 / (4 k): never above 4 x / T^2, (8.10).
//------------------------------------------------------------------------------
TEST(DescentGuidance, AimRuleBoundsTheBrakingToCome)
{
  for (int i {0}; i <= 250; ++i)
  {
    const double r {0.01 * i};
    // -a T^2 / x = (1 - s) (n + k s) with n = 6 r - 12, k = 36 - 12 r.
    const double n {6.0 * r - 12.0};
    const double k {36.0 - 12.0 * r};
    // The demand now is the value at s = 0.
    EXPECT_NEAR(
      sideways_demand(Vector3<double> {{1.0, 0.0, 0.0}},
        Vector3<double> {{r, 0.0, 0.0}}, 1.0)[0], -n, 1.0e-12);
    EXPECT_LE((n + k) * (n + k) / (4.0 * k), AIM_PEAK * (1.0 + 1.0e-14));
  }
  // An engine that has nothing left for the side must not aim to a side. With
  // fused multiplications, as on a GPU, the difference of the two equal squares
  // can be below zero; this build has none, see section 11 of the note.
  const LandingGuidance<double> guidance {
    LandingGuidance<double>::create(0.8, 0.03, 0.2, 1.0, 0.5)};
  const LandingGuidance<float> single {
    LandingGuidance<float>::create(0.8F, 0.03F, 0.2F, 1.0F, 0.5F)};
  std::mt19937 source {4};
  std::uniform_real_distribution<double> uniform {5.0, 60.0};
  for (int i {0}; i < 1000; ++i)
  {
    const double greatest {uniform(source)};
    EXPECT_LT(guidance.farthest_aim(greatest, greatest, 10.0), 1.0e-4);
    const float in_single {static_cast<float>(greatest)};
    EXPECT_LT(single.farthest_aim(in_single, in_single, 10.0F), 1.0F);
  }
}

//------------------------------------------------------------------------------
/// The laws that do not know the planet allow any rotation of the axes.
//------------------------------------------------------------------------------
TEST(DescentGuidance, LandingCommandTurnsWithTheAxes)
{
  const LandingGuidance<double> guidance {
    LandingGuidance<double>::create(0.6, 0.03, 0.2, 1.0, 0.5)};
  const LandingBurn<double> burn {Vacuum::burn(25.0)};
  const Quaternion<double> turn {
    normalized_quaternion(Quaternion<double> {{0.3, -0.8, 0.2, 0.6}})};
  const Matrix3<double> m {rotation_matrix(turn)};
  const auto t = [&](const Vector3<double>& v)
  {
    return matrix_vector_product(m, v);
  };
  for (const double height : {1500.0, 300.0, 20.0, 1.0})
  {
    const RelativeState<double> r {Vacuum {}.relative(
      height, 4.0 * std::sqrt(height), 9.0, -4.0, 25.0, 10.0)};
    const NavigationState<double> n {Vacuum::navigation(r)};
    RelativeState<double> r2 {
      t(r.position), t(r.velocity), t(r.up), t(r.gravity), r.height};
    NavigationState<double> n2 {n};
    n2.quaternion = hamilton_product(turn, n.quaternion);
    const LandingUpdate<double> a {landing_guidance(
      guidance, burn, r, n, LandingMemory<double>::start())};
    const LandingUpdate<double> b {landing_guidance(
      guidance, burn, r2, n2, LandingMemory<double>::start())};
    EXPECT_LT(
      distance(t(a.command.thrust_direction), b.command.thrust_direction),
      1.0e-12);
    EXPECT_NEAR(a.command.throttle, b.command.throttle, 1.0e-12);
    EXPECT_LT(
      distance(t(a.memory.aim_offset), b.memory.aim_offset), 1.0e-9);
    const DivertReach<double> one {
      divert_reach(guidance, burn, r, n, Vector3<double> {{0.0, 0.6, 0.8}})};
    const DivertReach<double> two {divert_reach(
      guidance, burn, r2, n2, t(Vector3<double> {{0.0, 0.6, 0.8}}))};
    EXPECT_NEAR(one.within_limits, two.within_limits, 1.0e-8);
    EXPECT_NEAR(one.greatest, two.greatest, 1.0e-8);
  }
}

//------------------------------------------------------------------------------
/// With a thrust that turns at once the best diversion is full acceleration one
/// way and then the other: v T / 2 + A T^2 / 4 - v^2 / (4 A), less the natural
/// range 0.4 v T.
//------------------------------------------------------------------------------
TEST(DescentGuidance, GreatestReachIsThatOfTwoFullAccelerations)
{
  const LandingBurn<double> burn {Vacuum::burn(0.0)};
  const double height {900.0};
  const double descent_speed {120.0};
  const double time {2.0 * height / (descent_speed + 1.0)};
  const double level {
    9.81 + (descent_speed * descent_speed - 1.0) / (2.0 * height)};
  for (const double tilt : {0.3, 1.2})
  {
    const LandingGuidance<double> guidance {
      LandingGuidance<double>::create(tilt, tilt, 1.0e7, 1.0, 0.5)};
    const double most {std::min(
      level * std::tan(tilt), std::sqrt(900.0 - level * level))};
    for (const double speed : {-30.0, 0.0, 30.0})
    {
      const RelativeState<double> r {
        Vacuum {}.relative(height, descent_speed, speed, 0.0, 0.0, 0.0)};
      const DivertReach<double> reach {divert_reach(
        guidance, burn, r, Vacuum::navigation(r),
        Vector3<double> {{0.0, 1.0, 0.0}})};
      const double expected {0.5 * speed * time + 0.25 * most * time * time -
        0.25 * speed * speed / most - 0.4 * speed * time};
      EXPECT_NEAR(reach.greatest, expected, 1.0e-3);
      EXPECT_LT(reach.within_limits, reach.greatest);
      EXPECT_GT(reach.within_limits, 0.0);
    }
  }
}

//------------------------------------------------------------------------------
/// Closed loop in uniform gravity: the site is met when it is within the reach,
/// and otherwise missed by what the law announces, upright and slow in both.
//------------------------------------------------------------------------------
TEST(DescentGuidance, VacuumLandingMeetsTheSiteOrSaysByHowMuchNot)
{
  const LandingGuidance<double> guidance {
    LandingGuidance<double>::create(0.6, 0.03, 0.25, 1.0, 0.5)};
  const double angles[4] {0.0, 1.5, 3.0, 4.5};
  for (const double switch_speed : {0.0, 30.0})
  {
    const LandingBurn<double> burn {Vacuum::burn(switch_speed)};
    for (const double angle : angles)
    {
      const Vector3<double> direction {
        {0.0, std::cos(angle), std::sin(angle)}};
      RelativeState<double> r {
        Vacuum {}.relative(1500.0, 150.0, 25.0, 0.0, 0.0, 0.0)};
      NavigationState<double> n {Vacuum::navigation(r)};
      const Vector3<double> natural {natural_displacement(burn, r, n)};
      const DivertReach<double> reach {
        divert_reach(guidance, burn, r, n, direction)};
      EXPECT_GT(reach.within_limits, 20.0);
      for (const double part : {0.9, 40.0})
      {
        const Vector3<double> site {
          add_scaled(natural, part * reach.within_limits, direction)};
        r = Vacuum {}.relative(1500.0, 150.0, 25.0, 0.0, site[1], site[2]);
        n = Vacuum::navigation(r);
        LandingMemory<double> memory {LandingMemory<double>::start()};
        LandingCommand<double> command {};
        const double step {0.01};
        int count {0};
        for (; r.height > 0.0 && count < 10000; ++count)
        {
          const LandingUpdate<double> next {
            landing_guidance(guidance, burn, r, n, memory)};
          command = next.command;
          memory = next.memory;
          const EngineCapability<double>& set {
            command.second_engines ? burn.second_engines : burn.first_engines};
          const Vector3<double> acceleration {add_scaled(
            r.gravity, set.thrust(command.throttle, 0.0) / n.mass,
            command.thrust_direction)};
          r.position = add_scaled(
            add_scaled(r.position, step, r.velocity), 0.5 * step * step,
            acceleration);
          r.velocity = add_scaled(r.velocity, step, acceleration);
          r.height = r.position[0];
          n.position = r.position;
          n.velocity = r.velocity;
          n.quaternion = command.quaternion;
          n.mass -= step * command.throttle * set.mass_flow;
        }
        ASSERT_LT(count, 10000);
        const Vector3<double> aside {{0.0, r.position[1], r.position[2]}};
        EXPECT_LT(-r.velocity[0], 1.3);
        EXPECT_LT(std::hypot(r.velocity[1], r.velocity[2]), 0.1);
        EXPECT_GT(command.thrust_direction[0], std::cos(0.031));
        EXPECT_LT(distance(aside, command.aim_offset), 0.3);
        if (part < 1.0)
        {
          EXPECT_LT(norm(aside), 0.3);
        }
        else
        {
          EXPECT_GT(norm(aside), part * reach.within_limits - reach.greatest);
        }
      }
    }
  }
}

TEST(DescentGuidance, InputsWithoutAnAnswerStillGiveACommand)
{
  const LandingGuidance<double> guidance {
    LandingGuidance<double>::create(0.6, 0.03, 0.2, 1.0, 0.5)};
  const Vector3<double> side {{0.0, 1.0, 0.0}};
  for (const double switch_speed : {0.0, 30.0})
  {
    const LandingBurn<double> burn {Vacuum::burn(switch_speed)};
    // On the ground and below it, at rest, rising, much too fast.
    for (const double height : {0.0, -3.0, 1.0e-6, 0.5, 50.0, 900.0})
    {
      for (const double speed : {-40.0, 0.0, 1.0, 900.0})
      {
        const RelativeState<double> r {
          Vacuum {}.relative(height, speed, 0.0, 0.0, 0.0, 0.0)};
        const NavigationState<double> n {Vacuum::navigation(r)};
        const LandingUpdate<double> next {landing_guidance(
          guidance, burn, r, n, LandingMemory<double>::start())};
        const Quaternion<double>& q {next.command.quaternion};
        EXPECT_NEAR(
          q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3], 1.0, 1.0e-12);
        EXPECT_NEAR(norm(next.command.thrust_direction), 1.0, 1.0e-12);
        EXPECT_GE(next.command.throttle, 0.0);
        EXPECT_LE(next.command.throttle, 1.0);
        EXPECT_EQ(next.memory.cut_off, height <= 0.0 || next.memory.cut_off);
        const DivertReach<double> reach {
          divert_reach(guidance, burn, r, n, side)};
        EXPECT_TRUE(std::isfinite(reach.within_limits));
        EXPECT_TRUE(std::isfinite(reach.greatest));
        EXPECT_LE(reach.within_limits, reach.greatest);
        if (height <= 0.0 || speed > 800.0)
        {
          EXPECT_EQ(reach.greatest, 0.0);
        }
      }
    }
  }
  // A slow vehicle near the ground is let go, whatever the engines can do.
  EXPECT_TRUE(can_finish(0.1, 0.2, 0.0, 2.0, 3.7, 3.8));
}

TEST(DescentGuidance, SettingsThatMakeNoSenseAreRefused)
{
  const double nan {std::numeric_limits<double>::quiet_NaN()};
  using Law = LandingGuidance<double>;
  EXPECT_THROW(Law::create(1.6, 0.03, 0.2, 1.0, 0.5), std::invalid_argument);
  EXPECT_THROW(Law::create(0.6, 0.7, 0.2, 1.0, 0.5), std::invalid_argument);
  EXPECT_THROW(Law::create(0.6, 0.03, -0.1, 1.0, 0.5), std::invalid_argument);
  EXPECT_THROW(Law::create(0.6, 0.03, 0.2, 0.0, 0.5), std::invalid_argument);
  EXPECT_THROW(Law::create(0.6, 0.03, 0.2, 1.0, nan), std::invalid_argument);
  EXPECT_THROW(
    EntryBounds<double>::create(0.0, 1.0e4, 1.3e5), std::invalid_argument);
  EXPECT_THROW(
    EntryBounds<double>::create(700.0, 1.4e5, 1.3e5), std::invalid_argument);
  EXPECT_THROW(
    EntryLimits<double>::create(nan, 4.0, 1.0e5, 4.5, HEATING),
    std::invalid_argument);
  EXPECT_THROW(entry_vehicle(-1.0e-3, 3.8e-3), std::invalid_argument);
  EXPECT_THROW(entry_vehicle(1.0e-3, 0.0), std::invalid_argument);
  EXPECT_THROW(
    CrossflowDrag<double>::create(-1.0, 0.0), std::invalid_argument);
  EXPECT_THROW(
    BellyFlopGuidance<double>::create(0.4, 0.0, 0.02), std::invalid_argument);
}

} // namespace Flight
} // namespace GoogleUnitTests
