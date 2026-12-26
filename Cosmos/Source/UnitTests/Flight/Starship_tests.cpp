//------------------------------------------------------------------------------
/// \file Starship_tests.cpp
/// \brief Tests of Flight/Starship against geometry, quadrature and the flying
///   simulation.
///
/// Derivation: documents/derivations/StarshipConfiguration.md. The golden
/// vectors compare this code with its Rust twin; here nothing is compared with
/// either, and the ways to the truth are others than those of the Rust tests:
/// a grid of small rings instead of formulas for volumes, an initial value
/// problem instead of Ritz's method for the wave in a ring, and the simulation
/// linearized by differences instead of the matrices of the pitch plane.
//------------------------------------------------------------------------------
#include "Atmosphere/Earth.h"
#include "Dynamics/FlexibleBody/EquationsOfMotion.h"
#include "Dynamics/Gimbal/ThrustWrench.h"
#include "Dynamics/PropellantSlosh/LateralSlosh.h"
#include "Dynamics/StructuralModes/BendingModes.h"
#include "Flight/Simulation/VehicleLoads.h"
#include "Flight/Starship/AerodynamicShape.h"
#include "Flight/Starship/AnnularSlosh.h"
#include "Flight/Starship/Data.h"
#include "Flight/Starship/LinearStability.h"
#include "Flight/Starship/MassModel.h"
#include "Flight/Starship/Outline.h"
#include "Flight/Starship/Raptor.h"
#include "Flight/Starship/StarshipError.h"
#include "Flight/Starship/Structure.h"
#include "Flight/Starship/Tanks.h"
#include "Flight/Starship/Vehicle.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <vector>

using namespace Flight::Starship;
using namespace Flight::Simulation;
using Dynamics::FlexibleBody::FlexibleAcceleration;
using Dynamics::FlexibleBody::FlexibleState;
using Dynamics::FlexibleBody::InternalFlow;
using Dynamics::FlexibleBody::ShapeIntegrals;
using Flight::Simulation::MassProperties;
using std::numbers::pi;

namespace
{

constexpr double DEGREE {pi / 180.0};

const Starship<double>& starship()
{
  static const auto data = Starship<double>::version_3();
  return data;
}

const ShapedVehicle<double, STACK_COORDINATES>& stack()
{
  static const auto shaped = starship().full_stack();
  return shaped;
}

const ShapedVehicle<double, STAGE_COORDINATES>& booster()
{
  static const auto shaped = starship().booster_alone();
  return shaped;
}

const ShapedVehicle<double, STAGE_COORDINATES>& ship()
{
  static const auto shaped = starship().ship_alone(false);
  return shaped;
}

/// Midpoint rule.
double integral(
  const std::function<double(double)>& function,
  const double from,
  const double to,
  const int steps)
{
  const double step {(to - from) / steps};
  double sum {0.0};
  for (int i {0}; i < steps; ++i)
  {
    sum += function(from + (i + 0.5) * step);
  }
  return sum * step;
}

/// What a call throws.
template <typename Call>
std::optional<StarshipError> error_of(const Call& call)
{
  try
  {
    call();
  }
  catch (const StarshipException& exception)
  {
    return exception.error();
  }
  return std::nullopt;
}

std::vector<double> masses_of(
  const auto& vehicle,
  const double fullness)
{
  double full[TANK_CAPACITY];
  double dry[TANK_CAPACITY];
  vehicle.full_tanks(full);
  vehicle.dry_tanks(dry);
  std::vector<double> masses;
  for (int k {0}; k < vehicle.tank_count; ++k)
  {
    masses.push_back(dry[k] + fullness * (full[k] - dry[k]));
  }
  return masses;
}

/// Mass, first moment and inertia of a stage as a rigid body.
ShapeIntegrals<double, 1> rigid(const StageMassModel<double>& model)
{
  const auto particles = model.particles<1>([](const double station)
  {
    return std::optional {BeamSection<double, 1>::undeformed(station)};
  });
  return ShapeIntegrals<double, 1>::from_particles(
    particles.data(), static_cast<int>(particles.size()));
}

} // namespace

//------------------------------------------------------------------------------
// The nose
//------------------------------------------------------------------------------

/// The arc drawn from its centre: a point at an angle phi from the base lies at
/// rho sin phi ahead and rho cos phi out from the centre, which is rho - R
/// beyond the axis. No square root and no arcsine of the class is used.
TEST(StarshipOutlineTests, AnArcTurnedAboutTheAxis)
{
  constexpr double base {4.5};
  constexpr double length {13.7};
  const TangentOgive<double> nose {base, length};
  // The centre is equally far from the base and from the tip.
  double low {base};
  double high {1.0e3};
  for (int i {0}; i < 200; ++i)
  {
    const double arc {0.5 * (low + high)};
    (std::hypot(length, arc - base) > arc ? low : high) = arc;
  }
  const double arc {0.5 * (low + high)};
  EXPECT_NEAR(nose.arc_radius(), arc, 1.0e-12 * arc);
  const double tip {std::atan2(length, arc - base)};
  double area {0.0};
  constexpr int steps {20'000};
  for (int i {0}; i < steps; ++i)
  {
    const double phi {(i + 0.5) / steps * tip};
    const double radius {arc * std::cos(phi) - (arc - base)};
    EXPECT_NEAR(nose.radius(arc * std::sin(phi)), radius, 1.0e-12);
    area += 2.0 * pi * radius * arc * tip / steps;
  }
  EXPECT_NEAR(nose.lateral_area(), area, 1.0e-8 * area);
  EXPECT_EQ(nose.radius(-1.0), base);
  EXPECT_EQ(nose.radius(length + 1.0), 0.0);
}

/// The nearest point of the wall is as far from the centre as the sphere's
/// radius, and no point is nearer.
TEST(StarshipOutlineTests, TheSphereTouchesTheWall)
{
  const TangentOgive<double> nose {4.5, 13.7};
  for (const double radius : {0.3, 1.0, 1.655, 3.0, 4.4})
  {
    const double at {nose.distance_of_inscribed_sphere(radius)};
    double nearest {1.0e9};
    for (int i {0}; i <= 200'000; ++i)
    {
      const double x {13.7 * i / 200'000.0};
      nearest = std::min(nearest, std::hypot(x - at, nose.radius(x)));
    }
    EXPECT_NEAR(nearest, radius, 1.0e-7);
  }
  EXPECT_NEAR(nose.distance_of_inscribed_sphere(4.5), 0.0, 1.0e-6);
}

/// Radii that no formula of the module gives: the surface of an ellipsoid by
/// its generating curve.
TEST(StarshipOutlineTests, DomesAreHalfEllipsoids)
{
  for (const double depth : {0.05, 1.0, 1.9, 2.25, 4.4, 4.5})
  {
    const double area {integral([depth](const double t)
    {
      return 2.0 * pi * 4.5 * std::cos(t) *
        std::hypot(4.5 * std::sin(t), depth * std::cos(t));
    }, 0.0, 0.5 * pi, 20'000)};
    EXPECT_NEAR(dome_area(4.5, depth), area, 1.0e-7 * area) << depth;
  }
}

/// The two numbers by which a dome becomes one ring, for the depth over radius
/// of the data.
TEST(StarshipMassModelTests, ADomeIsOneRing)
{
  for (const double depth : {1.9, 2.25})
  {
    double area {0.0};
    double height {0.0};
    double square {0.0};
    constexpr int steps {20'000};
    for (int i {0}; i < steps; ++i)
    {
      const double t {(i + 0.5) / steps * 0.5 * pi};
      const double part {
        std::cos(t) * std::hypot(4.5 * std::sin(t), depth * std::cos(t))};
      area += part;
      height += part * std::sin(t);
      square += part * std::cos(t) * std::cos(t);
    }
    EXPECT_NEAR(DOME_CENTROID, height / area, 0.03);
    EXPECT_NEAR(DOME_MEAN_SQUARE_RADIUS, square / area, 0.05);
  }
}

//------------------------------------------------------------------------------
// The engine
//------------------------------------------------------------------------------

/// Through the momentum theorem at the exit, F / (p_c A_t) =
/// (1 + gamma M^2) (p_e / p_c) eps, with the exit Mach number found by
/// bisection of the area ratio. The module uses the formula with a square root.
TEST(StarshipRaptorTests, HeatCapacityRatioGivesTheIdealThrust)
{
  for (const auto& data :
    {RaptorData<double>::sea_level(), RaptorData<double>::vacuum()})
  {
    const auto closure = RaptorClosure<double>::make(data);
    const double g {closure.heat_capacity_ratio};
    const double ratio {closure.exit_area / closure.throat_area};
    const auto temperature = [g](const double mach)
    {
      return 1.0 + 0.5 * (g - 1.0) * mach * mach;
    };
    double low {1.0};
    double high {20.0};
    for (int i {0}; i < 200; ++i)
    {
      const double mach {0.5 * (low + high)};
      const double area {std::pow(
        2.0 / (g + 1.0) * temperature(mach),
        0.5 * (g + 1.0) / (g - 1.0)) / mach};
      (area < ratio ? low : high) = mach;
    }
    const double pressure {std::pow(temperature(low), -g / (g - 1.0))};
    EXPECT_NEAR(
      (1.0 + g * low * low) * pressure * ratio,
      data.ideal_vacuum_thrust_coefficient, 1.0e-10);
  }
}

/// An engine that flies gives back the numbers that went in, and at sea level
/// 250 tf; both nozzles share one throat to the accuracy of the pressures.
TEST(StarshipRaptorTests, TheEngineReturnsItsData)
{
  const auto data = RaptorData<double>::sea_level();
  const auto engine = raptor_flight_engine(data, 0.2);
  const auto vacuum = Propulsion::LiquidRocketEngine::engine_output(
    engine, data.chamber_pressure, 0.0);
  EXPECT_NEAR(vacuum.thrust / data.vacuum_thrust, 1.0, 1.0e-12);
  EXPECT_NEAR(
    vacuum.thrust / vacuum.mass_flow / 9.80665, 350.0, 1.0e-9);
  const auto ground = Propulsion::LiquidRocketEngine::engine_output(
    engine, data.chamber_pressure, 101'325.0);
  EXPECT_FALSE(ground.separated);
  EXPECT_NEAR(ground.thrust / 9806.65, 250.0, 1.0e-3);
  const auto other = RaptorClosure<double>::make(RaptorData<double>::vacuum());
  EXPECT_NEAR(other.throat_area / engine.throat_area, 1.0, 1.0e-3);
}

//------------------------------------------------------------------------------
// Tanks
//------------------------------------------------------------------------------

namespace
{

/// Volumes by counting rings of a grid in the half plane of radius and
/// station, each given to the space it lies in.
template <std::size_t SPACES>
std::array<double, SPACES> counted_volumes(
  const double aft,
  const double forward,
  const double radius,
  const std::function<int(double, double)>& space_at)
{
  std::array<double, SPACES> volumes {};
  constexpr int columns {4000};
  constexpr int rows {900};
  const double dx {(forward - aft) / columns};
  const double dr {radius / rows};
  for (int i {0}; i < columns; ++i)
  {
    for (int j {0}; j < rows; ++j)
    {
      const double r {(j + 0.5) * dr};
      const int space {space_at(aft + (i + 0.5) * dx, r)};
      if (space >= 0)
      {
        volumes[static_cast<std::size_t>(space)] += 2.0 * pi * r * dr * dx;
      }
    }
  }
  return volumes;
}

double dome_depth_at(const double depth, const double radius, const double r)
{
  return depth * std::sqrt(std::max(0.0, 1.0 - r * r / (radius * radius)));
}

} // namespace

/// Every point of the hull belongs to one tank or to none. Each tank holds its
/// propellant with the stated part of it free.
TEST(StarshipTankTests, ShipTanksHoldTheirPropellant)
{
  auto data = ShipData<double>::version_3();
  const auto materials = MaterialData<double>::published();
  for (const double change : {1.0, 0.6})
  {
    data.dome_depth = 2.25 * change;
    data.ullage_fraction = 0.03 / change;
    const auto tanks = ShipTanks<double>::make(data, materials);
    const double forward {data.station(data.forward_dome_height)};
    const auto space_at = [&](const double x, const double r)
    {
      const double sag {dome_depth_at(data.dome_depth, 4.5, r)};
      if (x < tanks.aft_dome_station - sag || x > forward + sag)
      {
        return -1;
      }
      return x < tanks.common_dome_station - sag ? 0 : 1;
    };
    const auto volumes = counted_volumes<2>(
      tanks.aft_dome_station - 3.0, forward + 3.0, 4.5, space_at);
    const double filled {1.0 - data.ullage_fraction};
    EXPECT_NEAR(
      tanks.oxygen.propellant_mass / 1237.8 / volumes[0], filled, 5.0e-4);
    EXPECT_NEAR(
      tanks.methane.propellant_mass / 446.1 / volumes[1], filled, 5.0e-4);
    const double all {tanks.oxygen.propellant_mass +
      tanks.methane.propellant_mass + tanks.oxygen_header.propellant_mass +
      tanks.methane_header.propellant_mass};
    EXPECT_NEAR(all, 1.6e6, 1.0e-6);
    EXPECT_NEAR(
      (tanks.oxygen.propellant_mass + tanks.oxygen_header.propellant_mass) /
        (tanks.methane.propellant_mass + tanks.methane_header.propellant_mass),
      3.6, 1.0e-12);
  }
}

/// The common dome of the booster hangs into the oxygen with a hole for the
/// tube, whose inside belongs to the methane down to the thrust plate.
TEST(StarshipTankTests, BoosterTanksAreEquallyFull)
{
  auto data = BoosterData<double>::version_3();
  const auto materials = MaterialData<double>::published();
  for (const double tube : {1.5, 0.9})
  {
    data.transfer_tube_radius = tube;
    const auto tanks = BoosterTanks<double>::make(data, materials);
    const double top {data.station(data.wall_top_height)};
    const auto space_at = [&](const double x, const double r)
    {
      if (x > top + dome_depth_at(data.forward_dome_depth, 4.5, r))
      {
        return -1;
      }
      const bool is_over_dome {x > tanks.common_dome_station -
        dome_depth_at(data.common_dome_depth, 4.5, r)};
      return is_over_dome || r < tube ? 1 : 0;
    };
    const auto volumes =
      counted_volumes<2>(tanks.bottom_station, top + 2.0, 4.5, space_at);
    const double filled {1.0 - tanks.ullage_fraction};
    EXPECT_NEAR(tanks.oxygen_mass / 1237.8 / volumes[0], filled, 5.0e-4);
    const double methane {tanks.methane.propellant_mass + tanks.tube_mass};
    EXPECT_NEAR(methane / 446.1 / volumes[1], filled, 5.0e-4);
    EXPECT_NEAR(tanks.oxygen_mass + methane, 3.65e6, 1.0e-6);
    // What the tube holds up to the dome that would close it.
    const auto in_tube = counted_volumes<1>(
      tanks.bottom_station, tanks.common_dome_station, 4.5,
      [&](const double x, const double r)
      {
        return r < tube && x < tanks.common_dome_station -
          dome_depth_at(data.common_dome_depth, 4.5, r) ? 0 : -1;
      });
    EXPECT_NEAR(tanks.tube_mass / 446.1 / in_tube[0], 1.0, 2.0e-3);
  }
}

/// Neither header tank reaches through the nose, they touch each other, and
/// their fill is one level.
TEST(StarshipTankTests, HeaderTanksFitTheNose)
{
  const auto& tanks = starship().ship_tanks;
  const auto& data = starship().ship;
  const TangentOgive<double> nose {data.radius, data.nose_length};
  const double base {data.station(data.length - data.nose_length)};
  for (const auto& tank : {tanks.oxygen_header, tanks.methane_header})
  {
    for (int i {-100}; i <= 100; ++i)
    {
      const double x {tank.radius * i / 100.0};
      const double r {std::sqrt((tank.radius - x) * (tank.radius + x))};
      EXPECT_LE(r, nose.radius(tank.station + x - base) + 1.0e-9);
    }
  }
  EXPECT_NEAR(
    tanks.oxygen_header.station - tanks.methane_header.station,
    tanks.oxygen_header.radius + tanks.methane_header.radius, 1.0e-12);
  EXPECT_NEAR(
    tanks.oxygen_header.propellant_mass / (1237.8 * 19.0),
    tanks.methane_header.propellant_mass / (446.1 * 17.0), 1.0e-14);
}

//------------------------------------------------------------------------------
// Masses
//------------------------------------------------------------------------------

/// The tiles are an arc of 210 degrees, whose centroid is at R sin(psi) / psi
/// from the axis. On a conical wall both the mass per length and the arm grow
/// with the radius.
TEST(StarshipMassModelTests, TheHeatShieldIsAnArc)
{
  constexpr double psi {105.0 * DEGREE};
  StageMassModel<double> model;
  model.walls.push_back(WallSegment<double> {
    2.0, 9.0, 4.5, 1.5, 30.0, 8.0, psi, false});
  const auto body = rigid(model);
  const double slant {std::sqrt(1.0 + 9.0 / 49.0)};
  const auto radius = [](const double x)
  {
    return 4.5 - 3.0 * (x - 2.0) / 7.0;
  };
  const double skin {integral([&](const double x)
  {
    return 2.0 * pi * radius(x) * slant * 30.0;
  }, 2.0, 9.0, 10'000)};
  const double shield {integral([&](const double x)
  {
    return 2.0 * psi * radius(x) * slant * 8.0;
  }, 2.0, 9.0, 10'000)};
  EXPECT_NEAR(body.mass, skin + shield, 1.0e-7 * skin);
  EXPECT_NEAR(model.mass(), skin + shield, 1.0e-7 * skin);
  const double moment {integral([&](const double x)
  {
    return 2.0 * std::sin(psi) * radius(x) * radius(x) * slant * 8.0;
  }, 2.0, 9.0, 10'000)};
  // Seven strips of tiles as points: psi / 7 over its sine.
  EXPECT_NEAR(
    body.first_moment[2], moment * (psi / 7.0) / std::sin(psi / 7.0),
    1.0e-3 * moment);
  EXPECT_NEAR(body.first_moment[1], 0.0, 1.0e-9 * moment);
  // Everything is on the wall, so the roll inertia is the integral of m r^2.
  const double roll {integral([&](const double x)
  {
    return 2.0 * radius(x) * radius(x) * radius(x) * slant *
      (30.0 * pi + 8.0 * psi);
  }, 2.0, 9.0, 10'000)};
  EXPECT_NEAR(body.inertia[0][0], roll, 2.0e-4 * roll);
}

/// Steiner's theorem for the stage that moves.
TEST(StarshipMassModelTests, MovingAStageForward)
{
  const auto& model = starship().ship_structure;
  const auto here = rigid(model);
  const auto there = rigid(model.moved_forward(70.0));
  EXPECT_NEAR(there.mass, here.mass, 1.0e-9 * here.mass);
  EXPECT_NEAR(
    there.first_moment[0], here.first_moment[0] + 70.0 * here.mass,
    1.0e-9 * there.first_moment[0]);
  EXPECT_NEAR(there.first_moment[2], here.first_moment[2], 1.0);
  const double expected {here.inertia[1][1] + 140.0 * here.first_moment[0] +
    4900.0 * here.mass};
  EXPECT_NEAR(there.inertia[1][1], expected, 1.0e-9 * expected);
  EXPECT_NEAR(there.inertia[0][0], here.inertia[0][0], 1.0e-3);
}

/// The dry stages weigh what the data say, are symmetric about the plane of
/// symmetry, and the ship is heavier on the side of the tiles.
TEST(StarshipMassModelTests, StagesWeighWhatTheDataSay)
{
  const auto ship_body = rigid(starship().ship_structure);
  const auto booster_body = rigid(starship().booster_structure);
  EXPECT_NEAR(ship_body.mass, 126.0e3, 1.0e-6);
  EXPECT_NEAR(booster_body.mass, 319.0e3, 1.0e-6);
  EXPECT_NEAR(ship_body.first_moment[1], 0.0, 1.0e-6);
  EXPECT_NEAR(ship_body.inertia[0][1], 0.0, 1.0e-4);
  EXPECT_NEAR(ship_body.inertia[1][2], 0.0, 1.0e-4);
  EXPECT_GT(ship_body.first_moment[2], 0.0);
  // The grid fins at 0, 90 and 270 degrees leave one on the +z side.
  EXPECT_NEAR(booster_body.first_moment[1], 0.0, 1.0e-6);
  EXPECT_NEAR(
    booster_body.first_moment[2],
    4.5e3 * 6.8 + 1720.0 * 1.1 * (1.0 + 2.0 * std::cos(108.0 * DEGREE)),
    1.0e-5);
}

/// Ship and booster closed up as one shell: the sums of their walls meet, and
/// the joined vehicle weighs their sum.
TEST(StarshipMassModelTests, TheStackIsTheSumOfItsParts)
{
  const auto whole = starship().structure(Configuration::FullStack);
  EXPECT_NEAR(whole.mass(), 126.0e3 + 319.0e3 + 100.0e3 + 30'650.0, 1.0e-3);
  for (std::size_t i {1}; i < whole.walls.size(); ++i)
  {
    EXPECT_EQ(whole.walls[i].aft_station, whole.walls[i - 1].forward_station);
    EXPECT_GT(whole.walls[i].length(), 0.0);
  }
  const auto masses = masses_of(*stack().vehicle, 1.0);
  double total {stack().vehicle->structure_integrals.mass};
  for (const double mass : masses)
  {
    total += mass;
  }
  EXPECT_NEAR(total, 5'795'000.0, 1.0e-3);
}

//------------------------------------------------------------------------------
// The wave in a ring
//------------------------------------------------------------------------------

namespace
{

/// Shape, slope and three integrals of the wave r^2 f'' + r f' + (k^2 r^2 - 1)
/// f = 0 that leaves the inner wall with slope zero, at the outer wall: a
/// Runge-Kutta run across the ring.
struct Shot
{
  double value;
  double slope;
  /// Of f^2 r.
  double square;
  /// Of f r^2.
  double moment;
};

Shot shoot(const double k, const double inner, const double outer)
{
  using State = std::array<double, 4>;
  const auto rate = [k](const double r, const State& y)
  {
    return State {
      y[1], -y[1] / r - (k * k - 1.0 / (r * r)) * y[0], y[0] * y[0] * r,
      y[0] * r * r};
  };
  constexpr int steps {4000};
  const double h {(outer - inner) / steps};
  State y {1.0, 0.0, 0.0, 0.0};
  const auto moved = [](const State& a, const double by, const State& b)
  {
    State sum;
    for (std::size_t i {0}; i < 4; ++i)
    {
      sum[i] = a[i] + by * b[i];
    }
    return sum;
  };
  for (int i {0}; i < steps; ++i)
  {
    const double r {inner + i * h};
    const State a {rate(r, y)};
    const State b {rate(r + 0.5 * h, moved(y, 0.5 * h, a))};
    const State c {rate(r + 0.5 * h, moved(y, 0.5 * h, b))};
    const State d {rate(r + h, moved(y, h, c))};
    for (std::size_t j {0}; j < 4; ++j)
    {
      y[j] += h / 6.0 * (a[j] + 2.0 * b[j] + 2.0 * c[j] + d[j]);
    }
  }
  return Shot {y[0], y[1], y[2], y[3]};
}

} // namespace

TEST(StarshipAnnularSloshTests, TheWaveSolvesItsDifferentialEquation)
{
  // Inner and outer radius and what fourteen terms leave wrong. A thin tube
  // bends the wave like a^2 / r, which polynomials follow slowly.
  constexpr double radii[][3] {
    {1.5, 4.5, 1.0e-9}, {0.4, 4.5, 1.0e-5}, {2.9, 3.0, 1.0e-9}};
  for (const auto& r : radii)
  {
    // The first root of f'(outer) = 0 lies below 1 / inner, that of a thin
    // ring, and above 1 / outer.
    double low {1.0 / r[1]};
    double high {std::min(1.0 / r[0], 2.5 / r[1])};
    ASSERT_GT(shoot(low, r[0], r[1]).slope, 0.0);
    ASSERT_LT(shoot(high, r[0], r[1]).slope, 0.0);
    for (int i {0}; i < 45; ++i)
    {
      const double k {0.5 * (low + high)};
      (shoot(k, r[0], r[1]).slope > 0.0 ? low : high) = k;
    }
    const double k {0.5 * (low + high)};
    const Shot shot {shoot(k, r[0], r[1])};
    const auto ring = AnnularSlosh<double>::make(r[0], r[1]);
    EXPECT_NEAR(ring.wave_number / k, 1.0, r[2]) << r[0];
    EXPECT_NEAR(
      ring.deep_volume,
      pi * k * shot.moment * shot.moment / shot.square,
      10.0 * r[2] * ring.deep_volume);
    // Green's theorem: k^2 times the integral of f r^2 is r f between the
    // walls. It is why the pressure on the walls gives the slosh mass.
    EXPECT_NEAR(
      k * k * shot.moment, r[1] * shot.value - r[0], 1.0e-9 * r[1]);
  }
}

/// Without a tube the wave is that of the plain cylinder, for which
/// PropellantSlosh has its own solution.
TEST(StarshipAnnularSloshTests, WithoutATubeItIsACylinder)
{
  using namespace Dynamics::PropellantSlosh;
  const auto ring = AnnularSlosh<double>::make(0.0, 4.5);
  const auto tank = make_upright_cylinder(4.5, 40.0);
  for (const double depth : {0.9, 4.0, 25.0})
  {
    const double mass {1000.0 * pi * 4.5 * 4.5 * depth};
    const auto mode = LateralSlosh<double, 1>::evaluate(
      tank, make_liquid_state_with_mass(tank, 1000.0, 1.0e-6, 0.07, mass))
        .modes[0];
    EXPECT_NEAR(
      ring.frequency_squared_per_acceleration(depth) /
        mode.frequency_squared_per_acceleration, 1.0, 1.0e-10);
    EXPECT_NEAR(1000.0 * ring.volume(depth) / mode.mass, 1.0, 1.0e-10);
    EXPECT_NEAR(ring.height(depth), mode.station, 1.0e-10);
  }
}

/// The booster's oxygen flies with the frequency of the ring at every fill.
TEST(StarshipAnnularSloshTests, TheVehicleHasTheWaveOfTheRing)
{
  const auto& tank = stack().vehicle->tanks[StackTanks::BOOSTER_OXYGEN];
  const auto ring = AnnularSlosh<double>::make(1.5, 4.5);
  const auto plain =
    AnnularSlosh<double>::make(0.0, std::sqrt(4.5 * 4.5 - 1.5 * 1.5));
  for (int i {0}; i < tank.knot_count; ++i)
  {
    const auto& knot = tank.knots[i];
    const double depth {knot.mass / 1237.8 / (pi * (20.25 - 2.25))};
    const double square {
      knot.slosh_stiffness_per_acceleration / knot.slosh_mass};
    EXPECT_NEAR(
      square / ring.frequency_squared_per_acceleration(depth), 1.0, 1.0e-9);
    // Damping ratios stay: 2 zeta m omega / sqrt(a), so 1 % of baffles at any
    // axial acceleration.
    EXPECT_NEAR(
      knot.baffle_damping / (2.0 * knot.slosh_mass * std::sqrt(square)), 0.01,
      1.0e-12);
    EXPECT_NEAR(knot.slosh_mass, 1237.8 * plain.volume(depth), 1.0);
  }
}

//------------------------------------------------------------------------------
// Structure
//------------------------------------------------------------------------------

/// Free bending carries neither momentum nor spin. The shapes come from a beam
/// of lines and points; the integrals from particles on rings: in the loading
/// of the shapes the two must find the same orthogonality.
TEST(StarshipStructureTests, ShapesAreOrthogonalToRigidMotion)
{
  const auto reference =
    starship().reference_propellant(Configuration::FullStack);
  const auto& vehicle = *stack().vehicle;
  const double in_tube {starship().booster_tanks.tube_mass};
  std::vector<double> masses {
    reference.booster_oxygen, reference.booster_methane - in_tube, in_tube,
    reference.ship_oxygen, reference.ship_methane};
  double propellant[TANK_CAPACITY] {};
  std::copy(masses.begin(), masses.end(), propellant);
  MassProperties<double, STACK_COORDINATES> mass;
  mass_properties(vehicle, 1.0, propellant, mass);
  const auto& all = mass.integrals;
  const double pitch {std::sqrt(all.inertia[1][1])};
  for (const int i : {0, 2})
  {
    const double modal {std::sqrt(all.modal_mass[i][i])};
    // Correlations: one for a shape that is itself a rigid motion.
    EXPECT_LT(
      std::abs(all.translation_coupling[i][1]) /
        (modal * std::sqrt(all.mass)), 0.02) << i;
    EXPECT_LT(
      std::abs(all.rotation_coupling[i][2]) / (modal * pitch), 0.03) << i;
    EXPECT_LT(
      std::abs(all.modal_mass[0][2]) /
        std::sqrt(all.modal_mass[0][0] * all.modal_mass[2][2]), 0.03);
    // Both planes alike.
    EXPECT_NEAR(
      all.modal_mass[i][i] / all.modal_mass[i + 1][i + 1], 1.0, 2.0e-3);
  }
  EXPECT_LT(
    std::abs(all.translation_coupling[4][0]) /
      std::sqrt(all.mass * all.modal_mass[4][4]), 0.02);
}

/// A uniform tube without parts has the frequency of the free Euler beam,
/// (4.730 / l)^2 sqrt(E I / m), when it is long and thin.
TEST(StarshipStructureTests, ATubeVibratesLikeAFreeBeam)
{
  auto materials = MaterialData<double>::published();
  StageMassModel<double> model;
  constexpr double length {200.0};
  constexpr double radius {1.0};
  const double skin {materials.wall_thickness * materials.steel_density};
  model.walls.push_back(WallSegment<double> {
    0.0, length, radius, radius, skin, 0.0, 0.0, false});
  const auto beam = vehicle_beam<double>(model, materials, 2.25, {});
  const Dynamics::StructuralModes::BendingModes<double> modes {
    beam, beam_model<double>(), 1};
  const double bending {2.25 * materials.warm_youngs_modulus * pi * radius *
    radius * radius * materials.wall_thickness};
  const double expected {std::pow(4.730040745 / length, 2) *
    std::sqrt(bending / (2.0 * pi * radius * skin))};
  EXPECT_NEAR(modes.angular_frequencies()[0] / expected, 1.0, 2.0e-3);
}

/// Hydrostatics: liquid that stands still under the acceleration a presses on
/// the bottom with its weight per area and gives way like a spring. The column
/// around a core has the same section as the ring of the tank.
TEST(StarshipStructureTests, ColumnsHoldTheirLiquid)
{
  const auto propellant = starship().full_propellant();
  const auto columns =
    starship().columns(Configuration::FullStack, propellant);
  ASSERT_EQ(columns.size(), 5u);
  const double masses[] {
    propellant.booster_oxygen,
    propellant.booster_methane - starship().booster_tanks.tube_mass,
    starship().booster_tanks.tube_mass, propellant.ship_oxygen,
    propellant.ship_methane};
  const double areas[] {
    pi * (20.25 - 2.25), pi * 20.25, pi * 2.25, pi * 20.25, pi * 20.25};
  for (std::size_t k {0}; k < 5; ++k)
  {
    ASSERT_TRUE(columns[k].has_value());
    EXPECT_NEAR(columns[k]->mass() / masses[k], 1.0, 1.0e-12) << k;
    EXPECT_NEAR(columns[k]->area / areas[k], 1.0, 1.0e-12) << k;
  }
  // Pressure p opens the hull by 2 pi R w = 2 pi R p R^2 (1 - nu^2) / (E t)
  // per length when its ends are held, and squeezes the liquid by p A / K.
  const double opening {2.0 * pi * 4.5 * 4.5 * 4.5 * (1.0 - 0.09) /
    (214.1e9 * 3.97e-3)};
  EXPECT_NEAR(
    1.0 / columns[0]->effective_bulk_modulus,
    1.0 / 1.412e9 + opening / areas[0], 1.0e-15);
  // Stretching the hull by e narrows it by nu e and lifts the liquid.
  EXPECT_NEAR(
    columns[0]->wall_poisson_ratio * areas[0], 0.3 * pi * 20.25, 1.0e-9);
  EXPECT_EQ(columns[2]->wall_poisson_ratio, 0.0);
  // The propellant leaves the tube last.
  auto low = propellant;
  low.booster_methane = 50.0e3;
  const auto drained = starship().columns(Configuration::Booster, low);
  EXPECT_FALSE(drained[1].has_value());
  EXPECT_NEAR(drained[2]->mass(), 50.0e3, 1.0e-6);
}

//------------------------------------------------------------------------------
// The outer surface
//------------------------------------------------------------------------------

namespace
{

AerodynamicEnvironment<double> air_at(const double altitude)
{
  return AerodynamicEnvironment<double>::create(
    Atmosphere::Earth::us_standard_atmosphere_1976<double>()
      .state_at_altitude(altitude), 1200.0);
}

} // namespace

/// A stream from the other side with the flaps exchanged is the mirror image:
/// force and moment change like a vector and an axial vector.
TEST(StarshipAerodynamicShapeTests, TheVehiclesAreMirrorImagesOfThemselves)
{
  const auto& data = starship();
  const auto environment = air_at(30.0e3);
  const auto parts =
    stack_aerodynamics(data.booster, data.ship, data.unpublished);
  // Fins at 0, 90 and 270 degrees; flaps forward -y, +y, aft -y, +y.
  const std::vector<double> right {0.1, 0.2, -0.3, 0.4, 0.7, 0.9, 1.2};
  const std::vector<double> left {-0.1, 0.3, -0.2, 0.7, 0.4, 1.2, 0.9};
  const Vector3<double> velocity {{900.0, 250.0, 700.0}};
  const Vector3<double> mirrored {{900.0, -250.0, 700.0}};
  const auto a = rigid_load(parts, velocity, right, environment);
  const auto b = rigid_load(parts, mirrored, left, environment);
  const double force {Algebra::FixedSize::norm(a.force)};
  const double moment {Algebra::FixedSize::norm(a.moment)};
  constexpr double polar[] {1.0, -1.0, 1.0};
  for (int i {0}; i < 3; ++i)
  {
    EXPECT_NEAR(a.force[i], polar[i] * b.force[i], 1.0e-12 * force) << i;
    EXPECT_NEAR(a.moment[i], -polar[i] * b.moment[i], 1.0e-12 * moment) << i;
  }
}

/// The hinge line of a flap lies on the hull, the extended flap points away
/// from it, and folding moves the outer edge to leeward.
TEST(StarshipAerodynamicShapeTests, FlapsHangOnTheHull)
{
  const auto& data = starship().ship;
  for (const auto& flap : {data.forward_flaps, data.aft_flaps})
  {
    const auto right = flap_surface(data, flap, 1.0, 0.0);
    const auto left = flap_surface(data, flap, -1.0, 0.0);
    EXPECT_LT(right.hinge_position[1], 0.0);
    EXPECT_EQ(right.hinge_position[1], -left.hinge_position[1]);
    EXPECT_EQ(right.hinge_position[2], left.hinge_position[2]);
    const double radius {
      std::hypot(right.hinge_position[1], right.hinge_position[2])};
    const TangentOgive<double> nose {data.radius, data.nose_length};
    const double hull {nose.radius(right.hinge_position[0] -
      data.station(data.length - data.nose_length))};
    EXPECT_NEAR(radius, hull, 0.35);
    // The centroid, by turning the foot: height and radius of the data.
    const auto foot = hinge_foot(flap);
    const double normal[] {
      flap.centroid[0] - foot.point[0], flap.centroid[1] - foot.point[1]};
    EXPECT_NEAR(std::hypot(normal[0], normal[1]), foot.distance, 1.0e-12);
    EXPECT_NEAR(
      normal[0] * (flap.hinge_forward[0] - flap.hinge_aft[0]) +
        normal[1] * (flap.hinge_forward[1] - flap.hinge_aft[1]), 0.0, 1.0e-12);
  }
}

/// At entry, broadside: a moment found from the sum of forces at their
/// stations. Raising the centre of mass forward turns the ship nose down by the
/// normal force times the way.
TEST(StarshipAerodynamicShapeTests, MovingTheCentreOfMassTurnsTheMoment)
{
  const auto& data = starship();
  const auto parts = ship_aerodynamics(data.ship, data.unpublished);
  const auto environment = air_at(65.0e3);
  const std::vector<double> flaps {0.3, 0.3, 1.0, 1.0};
  const double angle {1.1};
  const Vector3<double> velocity {
    {6000.0 * std::cos(angle), 0.0, 6000.0 * std::sin(angle)}};
  const auto load = rigid_load(parts, velocity, flaps, environment);
  EXPECT_LT(load.force[2], 0.0);
  // The air pushes the falling ship aft as well: note, section 7.4.
  EXPECT_LT(load.force[0], 0.0);
  const auto moment = [&](const double station)
  {
    return pitching_moment<double>(
      parts, {{station, 0.0, 0.0}}, angle, 6000.0, flaps, environment);
  };
  EXPECT_NEAR(
    moment(24.0) - moment(22.0), 2.0 * load.force[2],
    1.0e-9 * std::abs(moment(22.0)));
  EXPECT_NEAR(moment(0.0), load.moment[1], 1.0e-9 * std::abs(moment(0.0)));
  // Trim is where nothing is left of the moment, and it falls there.
  const auto at_centre = [&](const double at)
  {
    return pitching_moment<double>(
      parts, {{22.57, 0.0, 0.1}}, at, 6000.0, flaps, environment);
  };
  const auto trims = stable_trim_angles<double>(at_centre, 0.0, pi);
  ASSERT_EQ(trims.size(), 1u);
  EXPECT_GT(at_centre(trims[0] - 1.0e-4), 0.0);
  EXPECT_LT(at_centre(trims[0] + 1.0e-4), 0.0);
}

/// The strips have the volume and the length of the outline.
TEST(StarshipAerodynamicShapeTests, StripsCoverTheOutline)
{
  const auto& data = starship();
  const auto parts =
    stack_aerodynamics(data.booster, data.ship, data.unpublished);
  EXPECT_NEAR(
    parts.strips.back().station - parts.strips.front().station, 119.0, 3.0);
  EXPECT_LE(parts.strips.size(), static_cast<std::size_t>(STRIP_CAPACITY));
  ASSERT_EQ(parts.end_faces.size(), 1u);
  EXPECT_NEAR(
    ship_origin(data.booster, data.ship),
    (72.3 - (2.58 - 3.5 / 13.0)) + 2.58, 1.0e-12);
  EXPECT_EQ(
    booster_aerodynamics(data.booster, data.unpublished).end_faces.size(), 2u);
}

//------------------------------------------------------------------------------
// The pitch plane against the simulation
//------------------------------------------------------------------------------

namespace
{

/// The attitude that the sensor sees per rad of gimbal deflection, from the
/// equations that the simulation solves: every column by a central difference
/// of its accelerations about steady flight along the axis.
///
/// Steady means that the thrust has compressed the vehicle and the axial mode
/// rests: with it at zero it would swing, and the liquid would feel that. With
/// `has_axial_mode` false nothing in the plane couples to it, as in the linear
/// model.
template <int N>
class LinearizedSimulation
{
  public:

    LinearizedSimulation(
      const FlightVehicle<double, N>& vehicle,
      const std::vector<double>& tank_masses,
      const double speed,
      const double altitude,
      const bool has_axial_mode = false):
      vehicle_{vehicle},
      speed_{speed},
      environment_{FlightEnvironment<double>::calm(
        Atmosphere::Planet<double>::earth(),
        Atmosphere::Earth::us_standard_atmosphere_1976<double>())}
    {
      std::copy(tank_masses.begin(), tank_masses.end(), propellant_);
      mass_properties(vehicle_, 1.0, propellant_, mass_);
      if (!has_axial_mode)
      {
        auto& integrals = mass_.integrals;
        integrals.translation_coupling[AXIAL][2] = 0.0;
        integrals.rotation_coupling[AXIAL][1] = 0.0;
        for (int i {0}; i < N; ++i)
        {
          if (i != AXIAL)
          {
            integrals.modal_mass[AXIAL][i] = 0.0;
            integrals.modal_mass[i][AXIAL] = 0.0;
          }
        }
      }
      // Over the equator, or so far away that there is no gravity.
      position_ = {{speed > 0.0 ?
        environment_.planet.equatorial_radius + altitude : 1.0e12, 0.0, 0.0}};
      if (!(speed > 0.0))
      {
        vehicle_.has_aerodynamics = false;
      }
      // Its equation is linear but for the products of deflections, so a few
      // secant steps from the spring alone bring it to rest.
      const double none[N] {};
      for (int i {0}; i < 20; ++i)
      {
        compression_ += at(none, none, 0.0, 0.0).generalized[AXIAL] *
          mass_.integrals.modal_mass[AXIAL][AXIAL] /
          vehicle_.structural_model.stiffness[AXIAL][AXIAL];
      }
    }

    /// Accelerations of O along z without gravity, about y, and of the
    /// coordinates, with the vehicle at an angle of attack.
    FlexibleAcceleration<double, N> at(
      const double (&displacement)[N],
      const double (&rate)[N],
      const double angle_of_attack,
      const double deflection)
    {
      auto state = FlexibleState<double, N>::rigid(
        position_, {}, {{1.0, 0.0, 0.0, 0.0}}, {});
      // The body axes are the inertial ones and the air turns with the planet.
      state.velocity = Algebra::FixedSize::add(
        Algebra::FixedSize::cross(
          Vector3<double> {{0.0, 0.0, environment_.planet.rotation_rate}},
          position_),
        Vector3<double> {{
          speed_ * std::cos(angle_of_attack), 0.0,
          speed_ * std::sin(angle_of_attack)}});
      if (!(speed_ > 0.0))
      {
        state.velocity = {};
      }
      for (int i {0}; i < N; ++i)
      {
        state.generalized_displacement[i] = displacement[i];
        state.generalized_velocity[i] = rate[i];
      }
      state.generalized_displacement[AXIAL] += compression_;
      EffectorNode<double> node {};
      for (int i {0}; i < vehicle_.engine_count; ++i)
      {
        const auto& engine = vehicle_.engines[i];
        node.chamber_pressure[i] = engine.engine.design_chamber_pressure;
        node.thrust_direction[i] = Dynamics::Gimbal::thrust_direction(
          Dynamics::Gimbal::GimbalAngles<double> {
            engine.has_actuator ? deflection : 0.0, 0.0});
      }
      const auto dispersions = FlightDispersions<double>::none();
      const StepConditions<double, N> step {
        &vehicle_, &environment_, &dispersions, &mass_,
        InternalFlow<double>::zero(), {}, nullptr};
      NoLoadItems items {};
      vehicle_loads(step, node, state, nullptr, items, loads);
      FlexibleAcceleration<double, N> found;
      EXPECT_TRUE(Dynamics::FlexibleBody::accelerations(
        mass_.integrals, state, loads.total, found));
      found.linear = Algebra::FixedSize::subtract(found.linear, loads.gravity);
      return found;
    }

    /// `-theta_m / delta` by the definitions of section 10: the acceleration of
    /// O along z turns the path, and with it the angle of attack.
    std::complex<double> attitude_response(const double angular_frequency)
    {
      const double none[N] {};
      std::vector<int> moving;
      for (int i {0}; i < N; ++i)
      {
        // Without the axial mode, which the linear model leaves out.
        if (vehicle_.sensor_section.slope_z[i] != 0.0 ||
          (i >= STRUCTURAL_COORDINATES && (i - STRUCTURAL_COORDINATES) % 2))
        {
          moving.push_back(i);
        }
      }
      const std::size_t count {moving.size()};
      const auto rows = [&](
        const FlexibleAcceleration<double, N>& plus,
        const FlexibleAcceleration<double, N>& minus,
        const double step)
      {
        std::vector<double> column {
          (plus.linear[2] - minus.linear[2]) / (2.0 * step),
          (plus.angular[1] - minus.angular[1]) / (2.0 * step)};
        for (const int i : moving)
        {
          column.push_back(
            (plus.generalized[i] - minus.generalized[i]) / (2.0 * step));
        }
        return column;
      };
      constexpr double step {1.0e-5};
      const auto by_angle =
        rows(at(none, none, step, 0.0), at(none, none, -step, 0.0), step);
      const auto by_deflection =
        rows(at(none, none, 0.0, step), at(none, none, 0.0, -step), step);
      const double axial {at(none, none, 0.0, 0.0).linear[0]};
      // Unknowns: a_z, theta, coordinates. Row by row: response - unknown = 0.
      using Number = std::complex<double>;
      const Number s {0.0, angular_frequency};
      const std::size_t size {count + 2};
      std::vector<std::vector<Number>> matrix(
        size, std::vector<Number>(size + 1, 0.0));
      for (std::size_t j {0}; j < count; ++j)
      {
        double shape[N] {};
        double back[N] {};
        shape[moving[j]] = 1.0e-4;
        back[moving[j]] = -1.0e-4;
        const auto stiffness = rows(
          at(shape, none, 0.0, 0.0), at(back, none, 0.0, 0.0), 1.0e-4);
        // The linear model leaves the damping of the air out: note, 10.3.
        const bool has_air {vehicle_.has_aerodynamics};
        vehicle_.has_aerodynamics = false;
        const auto damping = rows(
          at(none, shape, 0.0, 0.0), at(none, back, 0.0, 0.0), 1.0e-4);
        vehicle_.has_aerodynamics = has_air;
        for (std::size_t row {0}; row < size; ++row)
        {
          // Slosh damping grows with the root of the axial acceleration, which
          // is a little larger without drag.
          matrix[row][j + 2] = stiffness[row] + s * damping[row];
        }
      }
      for (std::size_t row {0}; row < size; ++row)
      {
        if (speed_ > 0.0)
        {
          matrix[row][0] = by_angle[row] / (s * speed_);
          matrix[row][1] = by_angle[row] * (1.0 - axial / (s * speed_));
        }
        matrix[row][size] = -by_deflection[row];
        matrix[row][row] -= row == 0 ? Number {1.0} : s * s;
      }
      // Gauss-Jordan.
      for (std::size_t k {0}; k < size; ++k)
      {
        std::size_t pivot {k};
        for (std::size_t i {k + 1}; i < size; ++i)
        {
          pivot = std::abs(matrix[i][k]) > std::abs(matrix[pivot][k]) ?
            i : pivot;
        }
        std::swap(matrix[pivot], matrix[k]);
        for (std::size_t i {0}; i < size; ++i)
        {
          if (i == k)
          {
            continue;
          }
          const Number factor {matrix[i][k] / matrix[k][k]};
          for (std::size_t j {k}; j <= size; ++j)
          {
            matrix[i][j] -= factor * matrix[k][j];
          }
        }
      }
      Number sensed {matrix[1][size] / matrix[1][1]};
      for (std::size_t j {0}; j < count; ++j)
      {
        // The section turns by theta_y = -w'.
        sensed -= vehicle_.sensor_section.slope_z[moving[j]] *
          matrix[j + 2][size] / matrix[j + 2][j + 2];
      }
      return -sensed;
    }

    VehicleLoads<double, N> loads {};

  private:

    static constexpr int AXIAL {4};

    FlightVehicle<double, N> vehicle_;
    double speed_;
    double compression_ {0.0};
    FlightEnvironment<double> environment_;
    double propellant_[TANK_CAPACITY] {};
    MassProperties<double, N> mass_;
    Vector3<double> position_;
};

/// The same loading for the linear model, thrust and drag as the simulation
/// has them.
template <int N>
Loading<double> loading_of(
  const FlightVehicle<double, N>& vehicle,
  const std::vector<double>& masses,
  const VehicleLoads<double, N>& loads,
  const double pressure)
{
  Loading<double> loading {
    masses, 0.0, 0.0, loads.thrust[0] - loads.external_force[0]};
  for (int i {0}; i < vehicle.engine_count; ++i)
  {
    const auto& engine = vehicle.engines[i];
    const double thrust {Propulsion::LiquidRocketEngine::engine_output(
      engine.engine, engine.engine.design_chamber_pressure, pressure).thrust};
    loading.thrust += thrust;
    loading.gimballed_thrust += engine.has_actuator ? thrust : 0.0;
  }
  return loading;
}

/// The largest difference of the two models over the frequencies of rigid
/// motion, slosh and bending, relative to the simulation.
template <int N>
double difference_in_vacuum(
  const FlightVehicle<double, N>& vehicle,
  const double fullness,
  const double highest)
{
  const auto masses = masses_of(vehicle, fullness);
  LinearizedSimulation<N> simulation {vehicle, masses, 0.0, 0.0};
  const double none[N] {};
  simulation.at(none, none, 0.0, 0.0);
  const PitchPlane<double> plane {
    vehicle, loading_of(vehicle, masses, simulation.loads, 0.0), std::nullopt};
  double worst {0.0};
  for (double w {0.05}; w < highest; w *= 1.15)
  {
    const auto expected = simulation.attitude_response(w);
    const auto found = plane.attitude_response(w);
    worst = std::max(worst, std::abs(
      std::complex<double> {found.real, found.imaginary} - expected) /
        std::abs(expected));
  }
  return worst;
}

} // namespace

/// In vacuum, signs and sizes of every term of the pitch plane: slosh springs,
/// the follower force of the engines, the shortening of the bent axis, and the
/// couplings of masses. What is left, up to 4e-3 next to resonances, is the
/// compression by the thrust, which moves the masses by up to a decimetre.
TEST(StarshipPitchPlaneTests, LinearizesTheSimulationInVacuum)
{
  for (const double fullness : {1.0, 0.55, 0.1})
  {
    EXPECT_LT(difference_in_vacuum(*stack().vehicle, fullness, 8.0), 6.0e-3)
      << fullness;
    EXPECT_LT(difference_in_vacuum(*booster().vehicle, fullness, 20.0), 6.0e-3)
      << fullness;
    EXPECT_LT(difference_in_vacuum(*ship().vehicle, fullness, 20.0), 6.0e-3)
      << fullness;
  }
}

/// Starship's engines sit at O, where the axis has not shortened yet. With the
/// same engines 20 m farther forward the term T S_ij(x_e) of equation (10.4)
/// counts; the simulation has it as work of the thrust.
TEST(StarshipPitchPlaneTests, LinearizesEnginesAheadOfTheOrigin)
{
  const auto shaped = starship().full_stack();
  auto& vehicle = *shaped.vehicle;
  for (int i {0}; i < vehicle.engine_section_count; ++i)
  {
    auto& engines = vehicle.engine_sections[i];
    ASSERT_TRUE(shaped.shapes.section(20.0, engines.section));
    ASSERT_TRUE(shaped.shapes.slope_products(20.0, engines.slope_products));
  }
  EXPECT_LT(difference_in_vacuum(vehicle, 0.55, 8.0), 6.0e-3);
  // Without that term the two models part.
  for (int i {0}; i < vehicle.engine_section_count; ++i)
  {
    for (auto& row : vehicle.engine_sections[i].slope_products)
    {
      std::fill(std::begin(row), std::end(row), 0.0);
    }
  }
  const auto masses = masses_of(vehicle, 0.55);
  const Loading<double> loading {masses, 8.4e7, 3.4e7, 0.0};
  const PitchPlane<double> without {vehicle, loading, std::nullopt};
  for (int i {0}; i < vehicle.engine_section_count; ++i)
  {
    auto& engines = vehicle.engine_sections[i];
    ASSERT_TRUE(shaped.shapes.slope_products(20.0, engines.slope_products));
  }
  const PitchPlane<double> with {vehicle, loading, std::nullopt};
  const auto a = with.attitude_response(5.0);
  const auto b = without.attitude_response(5.0);
  EXPECT_GT((a - b).magnitude(), 0.02 * a.magnitude());
}

/// At the greatest dynamic pressure, with the air: rigid motion and slosh. The
/// linear model leaves out the moment of the drag on the bent axis (note,
/// 10.3), which lowers the first bending frequency by half a percent. At that
/// resonance the two would differ by a quarter.
TEST(StarshipPitchPlaneTests, LinearizesTheSimulationInAir)
{
  constexpr double speed {460.0};
  constexpr double altitude {12.6e3};
  const auto& vehicle = *stack().vehicle;
  const auto masses = masses_of(vehicle, 0.6);
  LinearizedSimulation<STACK_COORDINATES> simulation {
    vehicle, masses, speed, altitude};
  const double none[STACK_COORDINATES] {};
  simulation.at(none, none, 0.0, 0.0);
  const auto& air = simulation.loads.condition;
  ASSERT_NEAR(air.airspeed, speed, 1.0e-3);
  const PitchPlane<double> plane {
    vehicle,
    loading_of(vehicle, masses, simulation.loads, air.atmosphere.pressure),
    AirStream<double> {speed, AerodynamicEnvironment<double>::create(
      air.atmosphere, 1200.0)}};
  EXPECT_GT(plane.aerodynamic_instability(), 0.05);
  double worst {0.0};
  for (double w {0.05}; w < 4.0; w *= 1.05)
  {
    const auto expected = simulation.attitude_response(w);
    const auto found = plane.attitude_response(w);
    worst = std::max(worst, std::abs(
      std::complex<double> {found.real, found.imaginary} - expected) /
        std::abs(expected));
  }
  EXPECT_LT(worst, 0.03);
}

/// Margins against the count of unstable poles. They come from different
/// equations: crossings of the loop gain, and turns of the characteristic
/// function. Gain and delay are taken to the margin, just short of it and just
/// past it.
TEST(StarshipPitchPlaneTests, PolesCrossAtTheMargins)
{
  const auto& vehicle = *stack().vehicle;
  const auto masses = masses_of(vehicle, 1.0);
  const Loading<double> loading {masses, 8.09e7, 3.187e7, 0.0};
  PitchLoop<double> loop {
    PitchPlane<double> {vehicle, loading, std::nullopt},
    ControlDesign<double>::make(
      ControlData<double>::stack_at_lift_off(), starship().unpublished, 0.02)};
  const auto margins = loop.margins();
  ASSERT_EQ(margins.unstable_poles, 0);
  const auto [up, down] = margins.gain_margins();
  ASSERT_TRUE(up.has_value());
  const auto scaled = [&loop](const double gain)
  {
    // w^2 and 2 zeta w both times the gain.
    PitchLoop<double> changed {loop};
    changed.control.natural_frequency *= std::sqrt(gain);
    changed.control.damping_ratio *= std::sqrt(gain);
    return changed.margins().unstable_poles;
  };
  EXPECT_EQ(scaled(0.98 * *up), 0);
  EXPECT_EQ(scaled(1.02 * *up), 2);
  // Delay turns the loop at the crossing whose margin is used up first.
  double least_delay {1.0e9};
  for (const auto& crossing : margins.gain_crossings)
  {
    const double phase {crossing.phase_margin > 0.0 ?
      crossing.phase_margin : crossing.phase_margin + 2.0 * pi};
    least_delay = std::min(least_delay, phase / crossing.angular_frequency);
  }
  const auto delayed = [&loop](const double delay)
  {
    PitchLoop<double> changed {loop};
    changed.control.delay += delay;
    return changed.margins().unstable_poles;
  };
  EXPECT_EQ(delayed(0.98 * least_delay), 0);
  EXPECT_EQ(delayed(1.02 * least_delay), 2);
}

/// Almost without control. A rigid vehicle at an angle of attack
/// alpha = theta + (a_z - a theta) / (s V) that the air turns over by mu alpha
/// has the poles of s^3 + (L / V) s^2 - mu s + mu a / V = 0 to first order in
/// 1 / V. The signs change twice, so two are real and positive: one near
/// sqrt(mu), by which it turns over, and a slow one near a / V, by which the
/// thrust bends the path.
TEST(StarshipPitchPlaneTests, TheAirLeavesTwoUnstablePolesWithoutControl)
{
  const auto& vehicle = *stack().vehicle;
  const auto masses = masses_of(vehicle, 0.6);
  const Loading<double> loading {masses, 8.4e7, 3.2e7, 5.0e6};
  const AirStream<double> air {460.0, air_at(12.6e3)};
  auto gains = ControlData<double>::stack_at_greatest_dynamic_pressure();
  gains.natural_frequency = 0.02;
  const PitchLoop<double> loop {
    PitchPlane<double> {vehicle, loading, air},
    ControlDesign<double>::make(gains, starship().unpublished, 0.02)};
  EXPECT_EQ(loop.margins().unstable_poles, 2);
}

//------------------------------------------------------------------------------
// Refusals
//------------------------------------------------------------------------------

TEST(StarshipErrorTests, ImpossibleDataAreRefused)
{
  using enum StarshipError;
  const auto materials = MaterialData<double>::published();
  EXPECT_EQ(error_of([] { TangentOgive<double> {4.5, 4.0}; }), InvalidOutline);
  EXPECT_EQ(error_of([] { TangentOgive<double> {-1.0, 4.0}; }), InvalidOutline);
  EXPECT_EQ(
    error_of([] { TangentOgive<double> {4.5, std::nan("")}; }),
    InvalidOutline);
  EXPECT_EQ(
    error_of([] { AnnularSlosh<double>::make(2.0, 2.0); }), InvalidTankData);
  EXPECT_EQ(
    error_of([] { AnnularSlosh<double>::make(std::nan(""), 2.0); }),
    InvalidTankData);
  auto engine = RaptorData<double>::sea_level();
  engine.vacuum_specific_impulse = 380.0;
  EXPECT_EQ(
    error_of([&] { RaptorClosure<double>::make(engine); }),
    EngineBetterThanIdeal);
  engine.vacuum_specific_impulse = 0.0;
  EXPECT_EQ(
    error_of([&] { RaptorClosure<double>::make(engine); }),
    NonPositiveEngineData);
  engine = RaptorData<double>::sea_level();
  engine.exit_diameter = 0.1;
  EXPECT_EQ(
    error_of([&] { RaptorClosure<double>::make(engine); }),
    NoHeatCapacityRatio);
  auto ship = ShipData<double>::version_3();
  ship.header_propellant_mass = 32.0e3;
  EXPECT_EQ(
    error_of([&] { ShipTanks<double>::make(ship, materials); }),
    PropellantDoesNotFit);
  ship = ShipData<double>::version_3();
  ship.propellant_mass = 2.0e6;
  EXPECT_EQ(
    error_of([&] { ShipTanks<double>::make(ship, materials); }),
    PropellantDoesNotFit);
  ship = ShipData<double>::version_3();
  ship.dry_mass = 30.0e3;
  EXPECT_EQ(
    error_of([&] { ship_mass_model(ship, materials); }), PartsHeavierThanStage);
  auto lower = BoosterData<double>::version_3();
  lower.propellant_mass = 4.0e6;
  EXPECT_EQ(
    error_of([&] { BoosterTanks<double>::make(lower, materials); }),
    PropellantDoesNotFit);
  EXPECT_EQ(
    error_of([&] { vehicle_beam<double>({}, materials, 1.0, {}); }), NoWalls);
  const auto& vehicle = *booster().vehicle;
  EXPECT_EQ(
    error_of([&] { highest_angular_frequency(vehicle, {1.0e5}); }),
    InvalidLoading);
  const auto masses = masses_of(vehicle, 0.5);
  const auto plane = [&](const Loading<double>& loading)
  {
    return error_of(
      [&] { PitchPlane<double> {vehicle, loading, std::nullopt}; });
  };
  EXPECT_EQ(plane({masses, 1.0e7, 0.0, 0.0}), InvalidLoading);
  EXPECT_EQ(plane({masses, 1.0e7, 2.0e7, 0.0}), InvalidLoading);
  EXPECT_EQ(plane({masses, 1.0e7, 1.0e7, 1.1e7}), InvalidLoading);
  EXPECT_EQ(plane({{}, 1.0e7, 1.0e7, 0.0}), InvalidLoading);
  EXPECT_FALSE(plane({masses, 1.0e7, 1.0e7, 0.0}).has_value());
  for (const double speed :
    {0.0, -100.0, std::nan(""), std::numeric_limits<double>::infinity()})
  {
    EXPECT_EQ(
      error_of([&] {
        PitchPlane<double> {
          vehicle, {masses, 1.0e7, 1.0e7, 0.0},
          AirStream<double> {speed, AerodynamicEnvironment<double>::create(
            Atmosphere::Earth::us_standard_atmosphere_1976<double>()
              .state_at_altitude(1.0e4), 1200.0)}};
      }),
      InvalidLoading);
  }
  auto gains = ControlData<double>::booster_alone();
  gains.natural_frequency = std::nan("");
  EXPECT_THROW(
    ControlDesign<double>::make(gains, starship().unpublished, 0.02),
    std::invalid_argument);
  // A loop that cannot be evaluated is not reported as stable.
  auto design = ControlDesign<double>::make(
    ControlData<double>::booster_alone(), starship().unpublished, 0.02);
  design.natural_frequency = std::nan("");
  const PitchLoop<double> loop {
    PitchPlane<double> {vehicle, {masses, 1.0e7, 1.0e7, 0.0}, std::nullopt},
    design};
  EXPECT_GT(loop.margins().unstable_poles, 0);
  auto unloaded = starship();
  unloaded.ship.payload_mass = 0.0;
  EXPECT_NEAR(
    unloaded.ship_alone(true).vehicle->structure_integrals.mass,
    unloaded.ship.dry_mass, 1.0e-6);
  EXPECT_STREQ(
    StarshipException {NoWalls}.what(), "Starship: NoWalls");
}
