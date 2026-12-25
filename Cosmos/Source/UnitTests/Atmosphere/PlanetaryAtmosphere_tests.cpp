//------------------------------------------------------------------------------
// Planets and the Earth's atmosphere. The mathematics is in
// documents/derivations/PlanetaryAtmospheres.md. The Rust module has its own
// tests; these reach the same truths by other routes.
//------------------------------------------------------------------------------
#include "Atmosphere/Earth.h"
#include "Atmosphere/Gas.h"
#include "Atmosphere/HydrostaticLayers.h"
#include "Atmosphere/Planet.h"
#include "Atmosphere/PlanetaryAtmosphere.h"

#include "Algebra/FixedSize/FixedSize.h"
#include "Astrodynamics/Frames.h"
#include "Astrodynamics/Geopotential.h"
#include "Astrodynamics/SatelliteModels.h"
#include "Numerical/ODE/StateVector.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

using Algebra::FixedSize::add_scaled;
using Algebra::FixedSize::dot;
using Algebra::FixedSize::Matrix3;
using Algebra::FixedSize::matrix_vector_product;
using Algebra::FixedSize::norm;
using Algebra::FixedSize::scale;
using Algebra::FixedSize::Vector3;
using Atmosphere::AtmosphereState;
using Atmosphere::avogadro_constant;
using Atmosphere::east_north_up;
using Atmosphere::geodetic_position;
using Atmosphere::GeodeticPosition;
using Atmosphere::geometric_altitude;
using Atmosphere::geopotential_altitude;
using Atmosphere::gravitational_acceleration;
using Atmosphere::gravitational_potential;
using Atmosphere::HydrostaticLayers;
using Atmosphere::HydrostaticState;
using Atmosphere::Layer;
using Atmosphere::logarithm_quotient;
using Atmosphere::MixtureComponent;
using Atmosphere::MolarMassPoint;
using Atmosphere::molar_gas_constant;
using Atmosphere::PerfectGas;
using Atmosphere::Planet;
using Atmosphere::PlanetaryAtmosphere;
using Atmosphere::position_from_geodetic;
using Atmosphere::surface_frame_velocity;
using Atmosphere::SutherlandViscosity;
using Atmosphere::TemperaturePoint;
using Atmosphere::UpperAtmosphereNode;
using Atmosphere::VibrationalMode;
using Atmosphere::Earth::us_standard_atmosphere_1976;
using Numerical::ODE::runge_kutta_4_step_state;

namespace Standard = Atmosphere::Earth;

// A kernel takes these by value.
static_assert(std::is_trivially_copyable_v<Planet<double>>);
static_assert(std::is_trivially_copyable_v<Planet<float>>);
static_assert(std::is_trivially_copyable_v<GeodeticPosition<double>>);
static_assert(std::is_trivially_copyable_v<PerfectGas<double>>);
static_assert(std::is_trivially_copyable_v<HydrostaticLayers<double>>);
static_assert(std::is_trivially_copyable_v<AtmosphereState<double>>);
static_assert(std::is_trivially_copyable_v<PlanetaryAtmosphere<double>>);
static_assert(std::is_trivially_copyable_v<PlanetaryAtmosphere<float>>);
static_assert(std::is_aggregate_v<Planet<double>>);
static_assert(std::is_aggregate_v<PerfectGas<double>>);
static_assert(std::is_aggregate_v<PlanetaryAtmosphere<double>>);
// nvcc allows 4096 bytes of kernel parameters on every architecture.
static_assert(sizeof(PlanetaryAtmosphere<double>) <= 3072);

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

double relative_difference(const double actual, const double expected)
{
  return std::abs(actual / expected - 1.0);
}

/// Composite Simpson rule. The number of intervals is even.
template <typename Function>
double simpson(
  const Function& f,
  const double lower,
  const double upper,
  const int intervals)
{
  const double width {(upper - lower) / intervals};
  double sum {f(lower) + f(upper)};
  for (int i {1}; i < intervals; ++i)
  {
    sum += (i % 2 == 1 ? 4.0 : 2.0) * f(lower + i * width);
  }
  return sum * width / 3.0;
}

/// Slope from four values, with an error of fourth order in the step.
template <typename Function>
double slope(const Function& f, const double x, const double step)
{
  return (8.0 * (f(x + step) - f(x - step)) -
    (f(x + 2.0 * step) - f(x - 2.0 * step))) / (12.0 * step);
}

Vector3<double> spherical(
  const double radius,
  const double latitude,
  const double longitude)
{
  return Vector3<double> {{
    radius * std::cos(latitude) * std::cos(longitude),
    radius * std::cos(latitude) * std::sin(longitude),
    radius * std::sin(latitude)}};
}

/// What holds air that turns with the planet: attraction plus centrifugal
/// acceleration.
Vector3<double> rest_gravity(
  const Planet<double>& planet,
  const Vector3<double>& position)
{
  Vector3<double> gravity {gravitational_acceleration(planet, position)};
  const double rate {planet.rotation_rate};
  gravity[0] += rate * rate * position[0];
  gravity[1] += rate * rate * position[1];
  return gravity;
}

} // namespace

//------------------------------------------------------------------------------
// Planet: gravity.
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
/// Newton's law, summed over a point and a ring in the equatorial plane. The
/// ring has moments of inertia C = m d^2 and A = m d^2 / 2, and
/// J2 = (C - A) / (M a^2) is what "unnormalized, positive when oblate" means.
/// The harmonic of degree 4 is smaller by (d / r)^2.
//------------------------------------------------------------------------------
TEST(PlanetTests, FieldIsThatOfAPointWithAnEquatorialRing)
{
  constexpr double ring_parameter {0.1};
  constexpr double ring_radius {0.01};
  constexpr double total_parameter {1.0 + ring_parameter};
  constexpr double harmonic {
    ring_parameter * ring_radius * ring_radius / (2.0 * total_parameter)};
  constexpr int points {180};
  const Planet<double> planet {
    Planet<double>::create(total_parameter, 1.0, 0.0, harmonic, 0.0, 1.0)};

  for (const double latitude : {-1.3, -0.6, 0.0, 0.2, 0.7, 1.1, 0.5 * pi})
  {
    const Vector3<double> position {spherical(1.2, latitude, 0.4)};
    double potential {1.0 / 1.2};
    Vector3<double> gravity {scale(position, -1.0 / (1.2 * 1.2 * 1.2))};
    for (int i {0}; i < points; ++i)
    {
      const double angle {2.0 * pi * i / points};
      const Vector3<double> arm {{
        ring_radius * std::cos(angle) - position[0],
        ring_radius * std::sin(angle) - position[1],
        -position[2]}};
      const double distance {norm(arm)};
      const double share {ring_parameter / points};
      potential += share / distance;
      gravity = add_scaled(
        gravity,
        share / (distance * distance * distance),
        arm);
    }
    const double tolerance {3.0e-4 * harmonic};
    EXPECT_NEAR(gravitational_potential(planet, position), potential, tolerance);
    const Vector3<double> actual {gravitational_acceleration(planet, position)};
    for (int i {0}; i < 3; ++i)
    {
      EXPECT_NEAR(actual[i], gravity[i], tolerance) << latitude << " " << i;
    }
  }
}

//------------------------------------------------------------------------------
/// The recurrence of Astrodynamics::Geopotential sums any normalized field. Cut
/// after degree 2, order 0 of the published coefficients it must give this one.
/// That checks -sqrt(5), the change of reference radius and the constants.
//------------------------------------------------------------------------------
TEST(PlanetTests, FieldIsThatOfThePublishedCoefficients)
{
  using Astrodynamics::Geopotential::NormalizedStokes;
  struct Field
  {
    Planet<double> planet;
    double gravitational_parameter;
    double reference_radius;
    double normalized_c20;
  };
  const Field fields[] {
    {Planet<double>::earth(), 3.986004415e14, 6378136.3, -4.84165371736e-4},
    {Planet<double>::mars(),
      4.2828372854187757e13, 3396000.0, -8.7502113235452894e-4}};
  for (const Field& field : fields)
  {
    const std::vector<NormalizedStokes> coefficients {
      {2, 0, field.normalized_c20, 0.0}};
    for (const double latitude : {-90.0, -50.0, 0.0, 10.0, 35.0, 89.999})
    {
      const Vector3<double> position {
        spherical(1.05 * field.reference_radius, latitude * degree, 2.0)};
      const auto expected = Astrodynamics::Geopotential::acceleration<double>(
        field.gravitational_parameter,
        field.reference_radius,
        2,
        0,
        coefficients,
        Astrodynamics::Geopotential::Vector3<double> {
          position[0], position[1], position[2]});
      const Vector3<double> actual {
        gravitational_acceleration(field.planet, position)};
      const double tolerance {3.0e-15 * norm(actual)};
      EXPECT_NEAR(actual[0], expected.x(), tolerance);
      EXPECT_NEAR(actual[1], expected.y(), tolerance);
      EXPECT_NEAR(actual[2], expected.z(), tolerance);
    }
  }
  // And the turning rate is the one the satellite models use.
  EXPECT_EQ(
    Planet<double>::earth().rotation_rate,
    Astrodynamics::SatelliteModels::earth_rotation_rate_iers<double>());
}

//------------------------------------------------------------------------------
/// The work of gravity along any path is the difference of the potential: here
/// a spiral that climbs from 200 to 30 000 km and passes over the pole.
//------------------------------------------------------------------------------
TEST(PlanetTests, WorkOfGravityIsTheDifferenceOfThePotential)
{
  // A J2 of 0.1 so that its share cannot hide.
  const Planet<double> planet {
    Planet<double>::create(3.986e14, 6.378e6, 0.0, 0.1, 0.0, 9.8)};
  const auto radius = [](const double t) { return 6.6e6 + 3.0e7 * t * t; };
  const auto latitude = [](const double t) { return -1.2 + 3.1 * t; };
  const auto longitude = [](const double t) { return 5.0 * t; };
  const auto power = [&](const double t)
  {
    const double r {radius(t)};
    const double phi {latitude(t)};
    const double lambda {longitude(t)};
    const Vector3<double> gravity {
      gravitational_acceleration(planet, spherical(r, phi, lambda))};
    const Vector3<double> outward {spherical(1.0, phi, lambda)};
    const Vector3<double> northward {spherical(1.0, phi + 0.5 * pi, lambda)};
    const Vector3<double> eastward {{-std::sin(lambda), std::cos(lambda), 0.0}};
    return 6.0e7 * t * dot(gravity, outward) +
      3.1 * r * dot(gravity, northward) +
      5.0 * r * std::cos(phi) * dot(gravity, eastward);
  };
  const auto potential = [&](const double t)
  {
    return gravitational_potential(
      planet, spherical(radius(t), latitude(t), longitude(t)));
  };
  const double work {simpson(power, 0.0, 1.0, 4000)};
  EXPECT_LT(relative_difference(work, potential(1.0) - potential(0.0)), 1.0e-9);
}

//------------------------------------------------------------------------------
/// Gauss's law: the flux of gravity through a closed surface is -4 pi GM if the
/// centre is inside and zero if it is not, whatever J2.
//------------------------------------------------------------------------------
TEST(PlanetTests, FluxThroughAClosedSurfaceCountsTheMassInside)
{
  const Planet<double> planet {
    Planet<double>::create(1.0, 1.0, 0.0, 0.1, 0.0, 1.0)};
  const auto flux = [&](const Vector3<double>& centre, const double radius)
  {
    constexpr int meridians {64};
    return simpson(
      [&](const double latitude)
      {
        double sum {0.0};
        for (int i {0}; i < meridians; ++i)
        {
          const Vector3<double> normal {
            spherical(1.0, latitude, 2.0 * pi * i / meridians)};
          sum += dot(
            gravitational_acceleration(
              planet, add_scaled(centre, radius, normal)),
            normal);
        }
        return sum * (2.0 * pi / meridians) * radius * radius *
          std::cos(latitude);
      },
      -0.5 * pi,
      0.5 * pi,
      600);
  };
  EXPECT_NEAR(
    flux(Vector3<double> {{0.5, -0.3, 0.4}}, 2.0), -4.0 * pi, 1.0e-8);
  EXPECT_NEAR(flux(Vector3<double> {{3.0, 0.5, 1.0}}, 1.5), 0.0, 1.0e-8);
}

//------------------------------------------------------------------------------
// Planet: geodetic coordinates.
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
/// A point of the ellipse is (a cos beta, b sin beta), its normal lies along
/// (b cos beta, a sin beta), and a step h along the normal has altitude h. No
/// use is made of position_from_geodetic. Below the surface this holds down to
/// the smallest radius of curvature, b^2 / a.
//------------------------------------------------------------------------------
TEST(PlanetTests, StepsAlongTheNormalAreAltitudes)
{
  const Planet<double> flat {
    Planet<double>::create(1.0e14, 6.0e6, 0.5, 0.0, 0.0, 9.0)};
  for (const Planet<double>& planet :
    {Planet<double>::earth(), Planet<double>::mars(), flat})
  {
    const double a {planet.equatorial_radius};
    const double b {planet.polar_radius()};
    for (int i {-18}; i <= 18; ++i)
    {
      const double beta {i * 5.0 * degree};
      const double cosine {i == 18 || i == -18 ? 0.0 : std::cos(beta)};
      const double sine {std::sin(beta)};
      const double length {std::hypot(b * cosine, a * sine)};
      for (const double altitude :
        {-0.9 * b * b / a, -11.0e3, 0.0, 8.0, 120.0e3, 1.0e7})
      {
        const double axis_distance {
          a * cosine + altitude * b * cosine / length};
        const Vector3<double> position {{
          axis_distance * std::cos(-2.5),
          axis_distance * std::sin(-2.5),
          b * sine + altitude * a * sine / length}};
        const GeodeticPosition<double> found {
          geodetic_position(planet, position)};
        EXPECT_NEAR(found.altitude, altitude, 1.0e-8);
        // An error of 1e-9 m in the position turns the normal by this much.
        const double tolerance {
          4.0e-9 / (b * b / a + std::min(altitude, 0.0)) + 1.0e-15};
        EXPECT_NEAR(found.latitude, std::atan2(a * sine, b * cosine), tolerance);
        if (cosine > 0.0)
        {
          EXPECT_NEAR(found.longitude, -2.5, 1.0e-15);
        }
      }
    }
  }
}

//------------------------------------------------------------------------------
/// The signed distance to a convex body is the greatest gap to a supporting
/// line, max over phi of p cos phi + z sin phi - h(phi) with
/// h = sqrt(a^2 cos^2 phi + b^2 sin^2 phi), inside as well as outside. The
/// greatest gap picks the right one of the normals through a point near the
/// centre, where there can be four.
//------------------------------------------------------------------------------
TEST(PlanetTests, AltitudeIsTheGreatestGapToASupportingLine)
{
  const Planet<double> flat {
    Planet<double>::create(1.0e14, 6.0e6, 0.3, 0.0, 0.0, 9.0)};
  for (const Planet<double>& planet : {Planet<double>::mars(), flat})
  {
    const double a {planet.equatorial_radius};
    const double b {planet.polar_radius()};
    for (int i {0}; i < 60; ++i)
    {
      // Points spread over the half plane, from the centre to 2.5 a.
      const double p {a * 2.5 * std::fmod(0.05 + 0.6180339887 * i, 1.0)};
      const double z {a * 2.5 * (2.0 * std::fmod(0.1 + 0.4142135624 * i, 1.0) -
        1.0)};
      const double shrink {i % 3 == 0 ? 0.04 : (i % 3 == 1 ? 0.3 : 1.0)};
      const auto gap = [&](const double phi)
      {
        return shrink * (p * std::cos(phi) + z * std::sin(phi)) -
          std::hypot(a * std::cos(phi), b * std::sin(phi));
      };
      double best {-0.5 * pi};
      constexpr int directions {4000};
      for (int k {1}; k <= directions; ++k)
      {
        const double phi {(static_cast<double>(k) / directions - 0.5) * pi};
        if (gap(phi) > gap(best))
        {
          best = phi;
        }
      }
      double step {pi / directions};
      while (step > 1.0e-9)
      {
        step *= 0.5;
        for (const double phi : {best - step, best + step})
        {
          if (std::abs(phi) <= 0.5 * pi && gap(phi) > gap(best))
          {
            best = phi;
          }
        }
      }
      const GeodeticPosition<double> found {geodetic_position(
        planet, Vector3<double> {{0.0, shrink * p, shrink * z}})};
      EXPECT_NEAR(found.altitude, gap(best), 2.0e-8) << i;
      EXPECT_NEAR(found.latitude, best, 1.0e-6) << i;
      EXPECT_NEAR(found.longitude, 0.5 * pi, 1.0e-15) << i;
    }
  }
}

//------------------------------------------------------------------------------
/// Moving along one geodetic coordinate moves along one local axis, at the rate
/// (N + h) cos phi, M + h and 1, with N and M the two radii of curvature.
//------------------------------------------------------------------------------
TEST(PlanetTests, AxesAreTheDirectionsOfTheCoordinateLines)
{
  const Planet<double> planet {Planet<double>::mars()};
  const double e_squared {planet.first_eccentricity_squared()};
  for (const double latitude : {-1.5, -0.8, 0.0, 0.3, 1.2})
  {
    const GeodeticPosition<double> here {latitude, 2.1, 45.0e3};
    const double w {
      std::sqrt(1.0 - e_squared * std::pow(std::sin(latitude), 2))};
    const double prime_vertical {planet.equatorial_radius / w};
    const double meridian {
      planet.equatorial_radius * (1.0 - e_squared) / (w * w * w)};
    const double rates[3] {
      (prime_vertical + here.altitude) * std::cos(latitude),
      meridian + here.altitude,
      1.0};
    const double steps[3] {1.0e-3, 1.0e-3, 1.0e3};
    const Matrix3<double> axes {east_north_up(here)};
    for (int line {0}; line < 3; ++line)
    {
      for (int i {0}; i < 3; ++i)
      {
        const double derivative {slope(
          [&](const double change)
          {
            const GeodeticPosition<double> moved {
              here.latitude + (line == 1 ? change : 0.0),
              here.longitude + (line == 0 ? change : 0.0),
              here.altitude + (line == 2 ? change : 0.0)};
            return position_from_geodetic(planet, moved)[i];
          },
          0.0,
          steps[line])};
        EXPECT_NEAR(derivative / rates[line], axes[line][i], 1.0e-11);
      }
    }
  }
}

//------------------------------------------------------------------------------
/// Astrodynamics::Frames iterates on the latitude itself. Away from the poles,
/// where that iteration is singular, the two inverses agree.
//------------------------------------------------------------------------------
TEST(PlanetTests, GeodeticInverseAgreesWithTheOneForSatellites)
{
  const Planet<double> planet {Planet<double>::earth()};
  for (int i {0}; i < 200; ++i)
  {
    const Vector3<double> position {spherical(
      6.36e6 + 9.0e6 * std::fmod(0.7548776662 * i, 1.0),
      1.55 * (2.0 * std::fmod(0.5698402910 * i, 1.0) - 1.0),
      6.2 * std::fmod(0.3141592654 * i, 1.0) - 3.1)};
    const auto expected = Astrodynamics::Frames::rectangular_to_geodetic<double>(
      Astrodynamics::Frames::Vector3<double> {
        position[0], position[1], position[2]},
      planet.equatorial_radius,
      planet.flattening);
    const GeodeticPosition<double> found {geodetic_position(planet, position)};
    EXPECT_NEAR(found.latitude, expected.latitude, 1.0e-14);
    EXPECT_NEAR(found.longitude, expected.longitude, 1.0e-15);
    EXPECT_NEAR(found.altitude, expected.height, 2.0e-8);
  }
}

//------------------------------------------------------------------------------
/// The places where formulas for geodetic coordinates usually break.
//------------------------------------------------------------------------------
TEST(PlanetTests, NoPositionIsSpecial)
{
  const Planet<double> planet {Planet<double>::earth()};
  const double b {planet.polar_radius()};
  for (const double x : {0.0, -0.0})
  {
    for (const double y : {0.0, -0.0})
    {
      const GeodeticPosition<double> north {
        geodetic_position(planet, Vector3<double> {{x, y, b + 7.0}})};
      EXPECT_EQ(north.latitude, 0.5 * pi);
      EXPECT_EQ(north.longitude, 0.0);
      EXPECT_NEAR(north.altitude, 7.0, 2.0e-9);
      const GeodeticPosition<double> south {
        geodetic_position(planet, Vector3<double> {{x, y, -b + 7.0}})};
      EXPECT_EQ(south.latitude, -0.5 * pi);
      EXPECT_EQ(south.longitude, 0.0);
      EXPECT_NEAR(south.altitude, -7.0, 2.0e-9);
      // The nearest points to the centre are the poles.
      const GeodeticPosition<double> centre {
        geodetic_position(planet, Vector3<double> {{x, y, 0.0}})};
      EXPECT_EQ(centre.latitude, 0.5 * pi);
      EXPECT_EQ(centre.longitude, 0.0);
      EXPECT_NEAR(centre.altitude, -b, 2.0e-9);
    }
  }
  // Inside the disc Z = 0, p < a e^2 the answer does not jump: it is the limit
  // from the north. Toward the rim the latitude tends to 0 and turns ever
  // faster with Z, by Z / (a e^2 sin^2 phi).
  const double focal {
    planet.equatorial_radius * planet.first_eccentricity_squared()};
  for (const double fraction : {0.1, 0.6, 0.99})
  {
    const GeodeticPosition<double> on {
      geodetic_position(planet, Vector3<double> {{fraction * focal, 0.0, 0.0}})};
    const GeodeticPosition<double> above {geodetic_position(
      planet, Vector3<double> {{fraction * focal, 0.0, 1.0e-3}})};
    EXPECT_NEAR(on.altitude, above.altitude, 1.1e-3);
    EXPECT_NEAR(
      on.latitude,
      above.latitude,
      1.1e-3 / (focal * std::pow(std::sin(on.latitude), 2)));
  }
  // A sphere has no such disc.
  const Planet<double> sphere {
    Planet<double>::create(1.0e14, 5.0e6, 0.0, 0.0, 0.0, 4.0)};
  EXPECT_EQ(
    geodetic_position(sphere, Vector3<double> {{0.0, 0.0, 0.0}}).altitude,
    -5.0e6);
  // A corrupted position must not come back as a number.
  for (const double bad : {not_a_number, infinity, -infinity})
  {
    for (int i {0}; i < 3; ++i)
    {
      Vector3<double> position {{7.0e6, 0.0, 0.0}};
      position[i] = bad;
      EXPECT_TRUE(
        std::isnan(geodetic_position(planet, position).altitude)) << i << bad;
      Vector3<double> interior {{0.0, 0.0, 0.0}};
      interior[i] = bad;
      EXPECT_TRUE(
        std::isnan(geodetic_position(planet, interior).altitude)) << i << bad;
    }
  }
  EXPECT_TRUE(std::isnan(gravitational_acceleration(
    planet, Vector3<double> {{0.0, 0.0, 0.0}})[0]));
}

//------------------------------------------------------------------------------
// Planet: rotation and the level surface.
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
/// Air at rest moves due east at Omega times the distance from the axis.
//------------------------------------------------------------------------------
TEST(PlanetTests, AirAtRestMovesEast)
{
  const auto check = [](const Planet<double>& planet, const double equator_speed)
  {
    for (const double latitude : {-1.2, 0.0, 0.5, 1.5})
    {
      const GeodeticPosition<double> here {latitude, -1.9, 30.0e3};
      const Vector3<double> position {position_from_geodetic(planet, here)};
      const Vector3<double> local {matrix_vector_product(
        east_north_up(here), surface_frame_velocity(planet, position))};
      EXPECT_NEAR(
        local[0],
        planet.rotation_rate * std::hypot(position[0], position[1]),
        1.0e-12);
      EXPECT_NEAR(local[1], 0.0, 1.0e-12);
      EXPECT_NEAR(local[2], 0.0, 1.0e-12);
    }
    EXPECT_NEAR(
      surface_frame_velocity(
        planet, Vector3<double> {{planet.equatorial_radius, 0.0, 0.0}})[1],
      equator_speed,
      5.0e-3);
  };
  check(Planet<double>::earth(), 465.10);
  check(Planet<double>::mars(), 240.73);
}

namespace
{

/// The radius of a level curve as the state of an ODE.
struct Radius
{
  double value;

  Radius add_scaled(const double factor, const Radius& direction) const
  {
    return Radius {value + factor * direction.value};
  }
};

/// The curve that starts on the equator and is everywhere normal to the plumb
/// line, by geocentric latitude in equal steps.
std::vector<Vector3<double>> plumb_level_curve(
  const Planet<double>& planet,
  const int steps)
{
  // d r / d psi = -r (g . north) / (g . outward).
  const auto rate = [&](const double latitude, const Radius& radius)
  {
    const Vector3<double> gravity {
      rest_gravity(planet, spherical(radius.value, latitude, 0.0))};
    return Radius {
      -radius.value * dot(gravity, spherical(1.0, latitude + 0.5 * pi, 0.0)) /
        dot(gravity, spherical(1.0, latitude, 0.0))};
  };
  std::vector<Vector3<double>> curve;
  Radius radius {planet.equatorial_radius};
  const double step {0.5 * pi / steps};
  curve.push_back(spherical(radius.value, 0.0, 0.0));
  for (int i {0}; i < steps; ++i)
  {
    radius = runge_kutta_4_step_state(rate, i * step, radius, step);
    curve.push_back(spherical(radius.value, (i + 1) * step, 0.0));
  }
  return curve;
}

} // namespace

//------------------------------------------------------------------------------
/// Walk from the equator to the pole along the horizontal of a plumb line. The
/// walk ends at the polar radius of level_flattening, which was found from the
/// potential without the way between.
//------------------------------------------------------------------------------
TEST(PlanetTests, AWalkAlongTheHorizontalEndsAtTheLevelPole)
{
  for (const Planet<double>& planet :
    {Planet<double>::earth(), Planet<double>::mars()})
  {
    const Planet<double> level {planet.with_level_flattening()};
    const std::vector<Vector3<double>> curve {plumb_level_curve(planet, 900)};
    EXPECT_NEAR(curve.back()[2], level.polar_radius(), 1.0e-6);
    // On the way it stays within 31 m of the ellipsoid with the same axes.
    for (const Vector3<double>& point : curve)
    {
      EXPECT_LT(std::abs(geodetic_position(level, point).altitude), 31.0);
    }
    // Only the shape changes.
    EXPECT_EQ(level.gravitational_parameter, planet.gravitational_parameter);
    EXPECT_EQ(level.second_zonal_harmonic, planet.second_zonal_harmonic);
    EXPECT_EQ(level.rotation_rate, planet.rotation_rate);
    EXPECT_EQ(level.standard_gravity, planet.standard_gravity);
  }
}

//------------------------------------------------------------------------------
/// The IAU spheroid of Mars is not a level surface. An atmosphere read at the
/// altitude above it is too thin by exp(-gap / 11 km), 18 percent at the pole.
//------------------------------------------------------------------------------
TEST(PlanetTests, LevelSurfaceOfMarsRisesAboveTheIauSpheroid)
{
  const Planet<double> mars {Planet<double>::mars()};
  const std::vector<Vector3<double>> curve {plumb_level_curve(mars, 3600)};
  const double expected[][2] {{30.0, 572.0}, {45.0, 1131.0}, {90.0, 2208.0}};
  for (const auto& [latitude, gap] : expected)
  {
    double nearest {infinity};
    double altitude {0.0};
    for (const Vector3<double>& point : curve)
    {
      const GeodeticPosition<double> found {geodetic_position(mars, point)};
      const double distance {std::abs(found.latitude - latitude * degree)};
      if (distance < nearest)
      {
        nearest = distance;
        altitude = found.altitude;
      }
    }
    EXPECT_NEAR(altitude, gap, 2.0) << latitude;
  }
  // The Earth's ellipsoid is one, but for the harmonics beyond J2.
  const Planet<double> earth {Planet<double>::earth()};
  EXPECT_NEAR(
    earth.with_level_flattening().polar_radius() - earth.polar_radius(),
    -9.6,
    0.05);
}

//------------------------------------------------------------------------------
/// Bruns: above a level surface with radii of curvature M and N, outside the
/// mass, gravity g with rotation falls at g (1 / M + 1 / N) + 2 Omega^2. So the
/// effective radius -2 g / (dg/dh) of a geopotential altitude is
/// 2 / (1 / M + 1 / N + 2 Omega^2 / g). It must give the pairs (g0, r0) that the
/// constants name: at 45.5425 degrees for the Earth, at 45 for Mars.
//------------------------------------------------------------------------------
TEST(PlanetTests, StandardGravityAndItsRadiusBelongToOneMiddleLatitude)
{
  const auto check = [](
    const Planet<double>& planet,
    const double latitude,
    const double effective_radius,
    const double gravity_tolerance)
  {
    const Planet<double> level {planet.with_level_flattening()};
    const GeodeticPosition<double> here {latitude, 0.3, 0.0};
    const double gravity {-dot(
      rest_gravity(level, position_from_geodetic(level, here)),
      east_north_up(here)[2])};
    const double e_squared {level.first_eccentricity_squared()};
    const double w {
      std::sqrt(1.0 - e_squared * std::pow(std::sin(latitude), 2))};
    const double a {level.equatorial_radius};
    const double curvature {w / a + w * w * w / (a * (1.0 - e_squared))};
    const double rate {level.rotation_rate};
    const double radius {2.0 / (curvature + 2.0 * rate * rate / gravity)};
    EXPECT_LT(
      relative_difference(planet.standard_gravity, gravity), gravity_tolerance);
    // The curvature is that of an ellipsoid and not of the level surface.
    EXPECT_LT(relative_difference(effective_radius, radius), 3.0e-4);
  };
  // The harmonics beyond J2 are worth 1e-5 of the Earth's gravity.
  check(
    Planet<double>::earth(),
    45.5425 * degree,
    Standard::effective_earth_radius,
    1.5e-5);
  check(
    Planet<double>::mars(),
    45.0 * degree,
    ::Atmosphere::mars_effective_radius,
    2.0e-6);
}

TEST(PlanetTests, ConstantsOutOfRangeAreRefused)
{
  const auto make = [](
    const double gm,
    const double a,
    const double f,
    const double j2,
    const double rate,
    const double g0)
  {
    return Planet<double>::create(gm, a, f, j2, rate, g0);
  };
  EXPECT_NO_THROW(make(1.0, 1.0, 0.0, -0.1, -1.0, 1.0));
  for (const double bad : {0.0, -1.0, infinity, not_a_number})
  {
    EXPECT_THROW(make(bad, 1.0, 0.0, 0.0, 0.0, 1.0), std::invalid_argument);
    EXPECT_THROW(make(1.0, bad, 0.0, 0.0, 0.0, 1.0), std::invalid_argument);
    EXPECT_THROW(make(1.0, 1.0, 0.0, 0.0, 0.0, bad), std::invalid_argument);
  }
  // An inverse flattening in the place of a flattening is one of them.
  for (const double bad : {-1.0e-9, 1.0, 298.257, not_a_number})
  {
    EXPECT_THROW(make(1.0, 1.0, bad, 0.0, 0.0, 1.0), std::invalid_argument);
  }
  for (const double bad : {infinity, -infinity, not_a_number})
  {
    EXPECT_THROW(make(1.0, 1.0, 0.0, bad, 0.0, 1.0), std::invalid_argument);
    EXPECT_THROW(make(1.0, 1.0, 0.0, 0.0, bad, 1.0), std::invalid_argument);
  }
}

TEST(PlanetTests, SinglePrecisionPlacesAVehicleWithinMetres)
{
  const Planet<double> planet {Planet<double>::earth()};
  const Planet<float> single {Planet<float>::earth()};
  for (int i {-18}; i <= 18; ++i)
  {
    for (const double altitude : {0.0, 12.0e3, 400.0e3})
    {
      const Vector3<double> position {position_from_geodetic(
        planet, GeodeticPosition<double> {i * 5.0 * degree, 0.7, altitude})};
      const Vector3<float> rounded {{
        static_cast<float>(position[0]),
        static_cast<float>(position[1]),
        static_cast<float>(position[2])}};
      EXPECT_NEAR(geodetic_position(single, rounded).altitude, altitude, 2.5);
      const Vector3<double> gravity {
        gravitational_acceleration(planet, position)};
      const Vector3<float> found {gravitational_acceleration(single, rounded)};
      for (int k {0}; k < 3; ++k)
      {
        EXPECT_NEAR(found[k], gravity[k], 1.0e-5);
      }
    }
  }
}

//------------------------------------------------------------------------------
// Gas.
//------------------------------------------------------------------------------

namespace
{

SutherlandViscosity<double> standard_viscosity()
{
  return SutherlandViscosity<double>::create(1.458e-6, 110.4);
}

PerfectGas<double> gas_with(const double molar_mass, const double gamma)
{
  return PerfectGas<double>::create(
    molar_gas_constant,
    avogadro_constant,
    molar_mass,
    gamma,
    standard_viscosity(),
    3.65e-10);
}

/// Carbon dioxide with its bending vibration, counted twice, and the two
/// stretches.
PerfectGas<double> carbon_dioxide()
{
  const VibrationalMode<double> modes[] {
    {959.7, 2.0}, {1918.0, 1.0}, {3380.0, 1.0}};
  return gas_with(0.0440095, 1.4).with_vibrational_modes(modes);
}

} // namespace

//------------------------------------------------------------------------------
/// The heat capacity of an oscillator is the variance of its energy over T^2.
/// Sum the variance over its levels n theta with Boltzmann's weights.
//------------------------------------------------------------------------------
TEST(PerfectGasTests, VibrationalHeatCapacityIsTheVarianceOfTheEnergy)
{
  constexpr double theta {960.0};
  constexpr double weight {1.9};
  const VibrationalMode<double> mode[] {{theta, weight}};
  const PerfectGas<double> gas {
    gas_with(0.044, 1.4).with_vibrational_modes(mode)};
  for (const double temperature : {120.0, 200.0, 300.0, 960.0, 5000.0})
  {
    double partition {0.0};
    double energy {0.0};
    double square {0.0};
    for (int n {400}; n >= 0; --n)
    {
      const double level {n * theta};
      const double boltzmann {std::exp(-level / temperature)};
      partition += boltzmann;
      energy += level * boltzmann;
      square += level * level * boltzmann;
    }
    const double mean {energy / partition};
    const double variance {square / partition - mean * mean};
    const double heat_capacity {
      2.5 + weight * variance / (temperature * temperature)};
    EXPECT_NEAR(
      gas.heat_capacity_ratio(temperature), 1.0 + 1.0 / heat_capacity, 1.0e-14);
  }
  // Frozen when cold and classical when hot.
  EXPECT_NEAR(gas.heat_capacity_ratio(10.0), 1.4, 1.0e-15);
  EXPECT_NEAR(
    gas.heat_capacity_ratio(1.0e9), 1.0 + 1.0 / (2.5 + weight), 1.0e-14);
  EXPECT_NEAR(
    gas.heat_capacity_ratio(infinity), 1.0 + 1.0 / (2.5 + weight), 1.0e-15);
}

//------------------------------------------------------------------------------
/// Per unit mass the gas constants R / M_i and the heat capacities add with the
/// mass fractions Y_i = x_i M_i / M.
//------------------------------------------------------------------------------
TEST(PerfectGasTests, MixtureAddsPerMassAsPerMole)
{
  // Nitrogen, oxygen, argon and carbon dioxide in dry air, rounded.
  const MixtureComponent<double> air[] {
    {0.78084, 0.0280134, 1.4},
    {0.20948, 0.0319988, 1.4},
    {0.00934, 0.039948, 5.0 / 3.0},
    {0.00034, 0.0440095, 1.4}};
  double mass {0.0};
  for (const MixtureComponent<double>& component : air)
  {
    mass += component.mole_fraction * component.molar_mass;
  }
  double gas_constant {0.0};
  double heat_capacity {0.0};
  for (const MixtureComponent<double>& component : air)
  {
    const double fraction {
      component.mole_fraction * component.molar_mass / mass};
    const double own_constant {molar_gas_constant / component.molar_mass};
    gas_constant += fraction * own_constant;
    heat_capacity +=
      fraction * own_constant / (component.heat_capacity_ratio - 1.0);
  }
  const PerfectGas<double> gas {PerfectGas<double>::from_composition(
    molar_gas_constant, avogadro_constant, air, standard_viscosity(), 3.65e-10)};
  EXPECT_LT(
    relative_difference(gas.molar_mass(), molar_gas_constant / gas_constant),
    1.0e-15);
  EXPECT_NEAR(
    gas.heat_capacity_ratio(300.0), 1.0 + gas_constant / heat_capacity, 1.0e-15);
  // The standard's M0 is this composition.
  EXPECT_NEAR(gas.molar_mass(), Standard::sea_level_molar_mass, 1.0e-6);
}

//------------------------------------------------------------------------------
/// A shock of vanishing strength moves at the speed of sound. The jump obeys
/// Rankine and Hugoniot, e2 - e1 = (p1 + p2) (v1 - v2) / 2, with the internal
/// energy of the vibrating molecules, so no derivative of the gas is taken.
//------------------------------------------------------------------------------
TEST(PerfectGasTests, AWeakShockMovesAtTheSpeedOfSound)
{
  constexpr double gas_constant {molar_gas_constant / 0.0440095};
  const auto energy = [](const double temperature)
  {
    double sum {2.5 * temperature};
    for (const auto& [theta, weight] :
      {std::pair {959.7, 2.0}, std::pair {1918.0, 1.0}, std::pair {3380.0, 1.0}})
    {
      sum += weight * theta / std::expm1(theta / temperature);
    }
    return gas_constant * sum;
  };
  const PerfectGas<double> gas {carbon_dioxide()};
  for (const double temperature : {150.0, 210.0, 400.0, 1200.0})
  {
    const double density {0.02};
    const double pressure {density * gas_constant * temperature};
    const auto shock_speed_squared = [&](const double compression)
    {
      const double behind {density * (1.0 + compression)};
      double low {0.9 * temperature};
      double high {1.1 * temperature};
      for (int i {0}; i < 80; ++i)
      {
        const double middle {0.5 * (low + high)};
        const double jump {energy(middle) - energy(temperature) -
          0.5 * (pressure + behind * gas_constant * middle) *
            (1.0 / density - 1.0 / behind)};
        (jump > 0.0 ? high : low) = middle;
      }
      const double raised {behind * gas_constant * 0.5 * (low + high)};
      return (raised - pressure) / (behind - density) * (behind / density);
    };
    // The first order in the strength cancels between a compression and an
    // expansion.
    const double squared {
      0.5 * (shock_speed_squared(1.0e-4) + shock_speed_squared(-1.0e-4))};
    EXPECT_LT(
      relative_difference(
        gas.speed_of_sound(temperature, 0.0440095), std::sqrt(squared)),
      2.0e-8);
  }
}

//------------------------------------------------------------------------------
/// Sutherland's law has the logarithmic slope 3/2 - T / (T + S): 1 at T = S,
/// 1/2 when hot, 3/2 when cold.
//------------------------------------------------------------------------------
TEST(PerfectGasTests, SutherlandLawHasSlopeOneAtItsOwnTemperature)
{
  const SutherlandViscosity<double> law {standard_viscosity()};
  const auto logarithmic_slope = [&](const double temperature)
  {
    return slope(
      [&](const double x) { return std::log(law.dynamic_viscosity(std::exp(x))); },
      std::log(temperature),
      1.0e-3);
  };
  EXPECT_NEAR(logarithmic_slope(110.4), 1.0, 1.0e-10);
  EXPECT_NEAR(logarithmic_slope(110.4e8), 0.5, 1.0e-7);
  EXPECT_NEAR(logarithmic_slope(110.4e-8), 1.5, 1.0e-7);
  // One measured point fixes the law.
  const SutherlandViscosity<double> fitted {
    SutherlandViscosity<double>::from_reference(
      law.dynamic_viscosity(273.15), 273.15, 110.4)};
  for (const double temperature : {90.0, 250.0, 1900.0})
  {
    EXPECT_LT(
      relative_difference(
        fitted.dynamic_viscosity(temperature),
        law.dynamic_viscosity(temperature)),
      1.0e-15);
  }
}

TEST(PerfectGasTests, ValuesInTheWrongUnitAreRefused)
{
  const SutherlandViscosity<double> viscosity {standard_viscosity()};
  const auto make = [&](
    const double r,
    const double n,
    const double m,
    const double gamma,
    const double sigma)
  {
    return PerfectGas<double>::create(r, n, m, gamma, viscosity, sigma);
  };
  const double n {avogadro_constant};
  EXPECT_NO_THROW(make(8.31432, 6.022169e23, 0.029, 1.4, 3.65e-10));
  EXPECT_THROW(make(8314.46, n, 0.029, 1.4, 3.65e-10), std::invalid_argument);
  EXPECT_THROW(make(287.05, n, 0.029, 1.4, 3.65e-10), std::invalid_argument);
  EXPECT_THROW(make(8.3145, 1.0e3 * n, 0.029, 1.4, 3.65e-10),
    std::invalid_argument);
  EXPECT_THROW(make(8.3145, n, 28.96, 1.4, 3.65e-10), std::invalid_argument);
  EXPECT_THROW(make(8.3145, n, 0.029, 1.0, 3.65e-10), std::invalid_argument);
  EXPECT_THROW(make(8.3145, n, 0.029, infinity, 3.65e-10),
    std::invalid_argument);
  EXPECT_THROW(make(8.3145, n, 0.029, 1.4, 3.65), std::invalid_argument);
  EXPECT_THROW(make(8.3145, n, 0.029, 1.4, 0.0), std::invalid_argument);
  for (int i {0}; i < 5; ++i)
  {
    double values[] {8.3145, n, 0.029, 1.4, 3.65e-10};
    values[i] = not_a_number;
    EXPECT_THROW(
      make(values[0], values[1], values[2], values[3], values[4]),
      std::invalid_argument) << i;
  }
  // The viscosity is an aggregate, so an unchecked one can arrive.
  EXPECT_THROW(
    PerfectGas<double>::create(
      8.3145, n, 0.029, 1.4, SutherlandViscosity<double> {-1.0, 110.4}, 3.6e-10),
    std::invalid_argument);
  EXPECT_THROW(
    SutherlandViscosity<double>::create(0.0, 110.4), std::invalid_argument);
  EXPECT_THROW(
    SutherlandViscosity<double>::create(1.0e-6, -1.0), std::invalid_argument);
  EXPECT_THROW(
    SutherlandViscosity<double>::from_reference(1.7e-5, 0.0, 110.4),
    std::invalid_argument);
  EXPECT_THROW(
    SutherlandViscosity<double>::from_reference(1.7e-5, infinity, 110.4),
    std::invalid_argument);

  const auto mix = [&](const std::vector<MixtureComponent<double>>& parts)
  {
    return PerfectGas<double>::from_composition(
      8.3145, n, parts, viscosity, 3.65e-10);
  };
  EXPECT_NO_THROW(mix({{0.95, 0.044, 1.4}, {0.05, 0.028, 1.4}}));
  EXPECT_THROW(mix({}), std::invalid_argument);
  EXPECT_THROW(mix({{95.0, 0.044, 1.4}, {5.0, 0.028, 1.4}}),
    std::invalid_argument);
  EXPECT_THROW(mix({{0.95, 0.044, 1.4}}), std::invalid_argument);
  EXPECT_THROW(mix({{1.05, 0.044, 1.4}, {-0.05, 0.028, 1.4}}),
    std::invalid_argument);
  EXPECT_THROW(mix({{0.95, 44.0, 1.4}, {0.05, 0.028, 1.4}}),
    std::invalid_argument);
  EXPECT_THROW(mix({{0.95, 0.044, 1.0}, {0.05, 0.028, 1.4}}),
    std::invalid_argument);
  EXPECT_THROW(mix({{0.95, 0.044, infinity}, {0.05, 0.028, 1.4}}),
    std::invalid_argument);

  const PerfectGas<double> gas {make(8.3145, n, 0.029, 1.4, 3.65e-10)};
  const std::vector<VibrationalMode<double>> five(5, {900.0, 0.1});
  EXPECT_THROW(gas.with_vibrational_modes(five), std::invalid_argument);
  for (const double bad : {0.0, -1.0, infinity, not_a_number})
  {
    const VibrationalMode<double> cold[] {{bad, 1.0}};
    const VibrationalMode<double> weightless[] {{900.0, bad}};
    EXPECT_THROW(gas.with_vibrational_modes(cold), std::invalid_argument);
    EXPECT_THROW(gas.with_vibrational_modes(weightless), std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// Hydrostatic layers.
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
/// H is the work against g = g0 (r0 / (r0 + z))^2, over g0.
//------------------------------------------------------------------------------
TEST(HydrostaticLayersTests, GeopotentialAltitudeIsTheWorkOfClimbing)
{
  constexpr double r0 {3380500.0};
  for (const double z : {-8.0e3, 2.0e3, 125.0e3, 5.0e5})
  {
    const double work {simpson(
      [&](const double height)
      {
        return std::pow(r0 / (r0 + height), 2);
      },
      0.0,
      z,
      400)};
    const double h {geopotential_altitude(r0, z)};
    EXPECT_LT(relative_difference(h, work), 1.0e-12);
    EXPECT_LT(relative_difference(geometric_altitude(r0, h), z), 1.0e-15);
  }
}

//------------------------------------------------------------------------------
/// A column whose temperature falls at g0 / c_p has one entropy: p / rho^gamma
/// is the same at every height.
//------------------------------------------------------------------------------
TEST(HydrostaticLayersTests, AdiabaticLapseRateMakesOneEntropy)
{
  constexpr double gamma {1.31};
  constexpr double molar_mass {0.0434};
  constexpr double g0 {3.7187};
  const double c_p {
    gamma / (gamma - 1.0) * molar_gas_constant / molar_mass};
  const Layer<double> layer[] {{-4000.0, -g0 / c_p}};
  const PerfectGas<double> gas {gas_with(molar_mass, gamma)};
  const HydrostaticLayers<double> column {HydrostaticLayers<double>::create(
    gas, g0, 3380500.0, layer, 240.0, 900.0)};
  const auto entropy = [&](const double h)
  {
    const HydrostaticState<double> state {column.state(h)};
    const double density {gas.density(
      state.molecular_scale_temperature, state.pressure, molar_mass)};
    return state.pressure / std::pow(density, gamma);
  };
  // The temperature would reach zero 54 km above the base.
  for (const double h : {-12.0e3, 0.0, 9.0e3, 25.0e3, 45.0e3})
  {
    EXPECT_LT(relative_difference(entropy(h), entropy(-4000.0)), 2.0e-14) << h;
  }
}

//------------------------------------------------------------------------------
/// Pressure knows the temperature only through the integral of dH / T_M, so a
/// layer acts like an isothermal one at the logarithmic mean of its ends. The
/// whole standard column, from sea level to 84 852 m, one layer at a time.
//------------------------------------------------------------------------------
TEST(HydrostaticLayersTests, EachLayerActsAtItsLogarithmicMeanTemperature)
{
  const double bases[] {0.0, 11.0e3, 20.0e3, 32.0e3, 47.0e3, 51.0e3, 71.0e3,
    84852.0};
  const double temperatures[] {288.15, 216.65, 216.65, 228.65, 270.65, 270.65,
    214.65, 186.946};
  constexpr double kappa {9.80665 * 0.0289644 / 8.31432};
  const PlanetaryAtmosphere<double> air {us_standard_atmosphere_1976<double>()};
  double logarithm {std::log(101325.0)};
  for (int i {0}; i < 7; ++i)
  {
    const double ratio {temperatures[i + 1] / temperatures[i]};
    const double mean {ratio == 1.0 ? temperatures[i] :
      (temperatures[i + 1] - temperatures[i]) / std::log(ratio)};
    logarithm -= kappa * (bases[i + 1] - bases[i]) / mean;
    const double z {
      geometric_altitude(Standard::effective_earth_radius, bases[i + 1])};
    EXPECT_NEAR(
      std::log(air.state_at_altitude(z).pressure), logarithm, 5.0e-14) << i;
  }
}

//------------------------------------------------------------------------------
/// The standard library's log1p takes the way through a zero lapse rate that
/// logarithm_quotient is built to find.
//------------------------------------------------------------------------------
TEST(HydrostaticLayersTests, NothingIsLostWhereTheLapseRateVanishes)
{
  EXPECT_EQ(logarithm_quotient(0.0), 1.0);
  EXPECT_EQ(logarithm_quotient(-0.0), 1.0);
  for (int exponent {-320}; exponent <= 3; ++exponent)
  {
    for (const double digits : {1.0, 3.7, 8.9})
    {
      const double x {digits * std::pow(10.0, exponent)};
      EXPECT_LT(
        relative_difference(logarithm_quotient(x), std::log1p(x) / x), 5.0e-16);
      if (x < 0.95)
      {
        EXPECT_LT(
          relative_difference(logarithm_quotient(-x), std::log1p(-x) / -x),
          5.0e-16);
      }
    }
  }
  // The pressure at the top of a layer, for lapse rates from cold to warm. An
  // isothermal column of 216.65 K weighs the same as its neighbours do.
  const PerfectGas<double> gas {gas_with(0.0289644, 1.4)};
  const auto pressure = [&](const double lapse_rate)
  {
    const Layer<double> layer[] {{0.0, lapse_rate}};
    return HydrostaticLayers<double>::create(
      gas, 9.80665, 6356766.0, layer, 216.65, 1.0).state(9000.0).pressure;
  };
  const double exponent {
    9.80665 * 0.0289644 / molar_gas_constant * 9000.0 / 216.65};
  EXPECT_LT(relative_difference(pressure(0.0), std::exp(-exponent)), 1.0e-15);
  for (const double lapse_rate : {1.0e-20, 1.0e-13, 1.0e-10, 1.0e-7})
  {
    // d ln p / dL = kappa D^2 / (2 T^2) at L = 0.
    const double change {exponent * 9000.0 / (2.0 * 216.65) * lapse_rate};
    EXPECT_NEAR(
      pressure(lapse_rate) / pressure(0.0) - 1.0,
      change,
      1.0e-15 + 0.05 * change);
    EXPECT_NEAR(
      pressure(-lapse_rate) / pressure(0.0) - 1.0,
      -change,
      1.0e-15 + 0.05 * change);
  }
}

//------------------------------------------------------------------------------
/// The balance is linear in p: a column may be scaled to the pressure measured
/// at any height, and keeps every ratio.
//------------------------------------------------------------------------------
TEST(HydrostaticLayersTests, AMeasuredPressureAnywhereFixesTheColumn)
{
  const TemperaturePoint<double> points[] {
    {-3000.0, 236.0}, {5000.0, 215.0}, {30.0e3, 170.0}, {60.0e3, 145.0}};
  const HydrostaticLayers<double> guess {
    HydrostaticLayers<double>::through_temperatures(
      gas_with(0.0434, 1.3), 3.7187, 3380500.0, points, 1.0)};
  for (const TemperaturePoint<double>& point : points)
  {
    EXPECT_NEAR(
      guess.state(point.altitude).molecular_scale_temperature,
      point.temperature,
      1.0e-13);
  }
  // Half way between two points, and above the last.
  EXPECT_NEAR(
    guess.state(17.5e3).molecular_scale_temperature, 192.5, 1.0e-13);
  EXPECT_NEAR(guess.state(90.0e3).molecular_scale_temperature, 145.0, 1.0e-13);

  for (const double height : {-5000.0, 0.0, 41.0e3, 95.0e3})
  {
    const HydrostaticLayers<double> column {
      guess.with_pressure_at(height, 611.0)};
    EXPECT_LT(
      relative_difference(column.state(height).pressure, 611.0), 1.0e-15);
    const double factor {column.state(0.0).pressure / guess.state(0.0).pressure};
    for (const double other : {-3000.0, 12.0e3, 70.0e3})
    {
      EXPECT_LT(
        relative_difference(
          column.state(other).pressure / guess.state(other).pressure, factor),
        1.0e-15);
      EXPECT_EQ(
        column.state(other).molecular_scale_temperature,
        guess.state(other).molecular_scale_temperature);
    }
  }
}

TEST(HydrostaticLayersTests, ColumnsThatCannotStandAreRefused)
{
  using Column = HydrostaticLayers<double>;
  const PerfectGas<double> gas {gas_with(0.029, 1.4)};
  const std::vector<Layer<double>> good {{0.0, -6.5e-3}, {11.0e3, 0.0}};
  EXPECT_NO_THROW(Column::create(gas, 9.8, 6.4e6, good, 288.0, 1.0e5));
  for (const double bad : {0.0, -1.0, infinity, not_a_number})
  {
    EXPECT_THROW(Column::create(gas, bad, 6.4e6, good, 288.0, 1.0e5),
      std::invalid_argument);
    EXPECT_THROW(Column::create(gas, 9.8, bad, good, 288.0, 1.0e5),
      std::invalid_argument);
    EXPECT_THROW(Column::create(gas, 9.8, 6.4e6, good, bad, 1.0e5),
      std::invalid_argument);
    EXPECT_THROW(Column::create(gas, 9.8, 6.4e6, good, 288.0, bad),
      std::invalid_argument);
  }
  const std::vector<std::vector<Layer<double>>> impossible {
    {},
    std::vector<Layer<double>>(17, {0.0, 0.0}),
    {{0.0, 0.0}, {0.0, 0.0}},
    {{5.0e3, 0.0}, {4.0e3, 0.0}},
    {{0.0, 0.0}, {not_a_number, 0.0}},
    {{-infinity, 0.0}},
    {{0.0, 0.0}, {infinity, 0.0}},
    {{0.0, not_a_number}},
    // Kelvin per kilometre.
    {{0.0, -6.5}, {11.0e3, 0.0}}};
  for (const std::vector<Layer<double>>& layers : impossible)
  {
    EXPECT_THROW(Column::create(gas, 9.8, 6.4e6, layers, 288.0, 1.0e5),
      std::invalid_argument);
  }
  // Sixteen are allowed.
  std::vector<Layer<double>> many;
  for (int i {0}; i < 16; ++i)
  {
    many.push_back({1000.0 * i, i % 2 == 0 ? -1.0e-3 : 1.0e-3});
  }
  EXPECT_NO_THROW(Column::create(gas, 9.8, 6.4e6, many, 288.0, 1.0e5));

  const std::vector<std::vector<TemperaturePoint<double>>> broken {
    {},
    std::vector<TemperaturePoint<double>>(17, {0.0, 200.0}),
    {{0.0, 200.0}, {0.0, 210.0}},
    {{0.0, 200.0}, {1.0e3, 0.0}},
    {{0.0, 200.0}, {1.0e3, not_a_number}, {2.0e3, 200.0}},
    {{not_a_number, 200.0}, {1.0e3, 200.0}},
    {{0.0, -40.0}}};
  for (const std::vector<TemperaturePoint<double>>& points : broken)
  {
    EXPECT_THROW(
      Column::through_temperatures(gas, 9.8, 6.4e6, points, 1.0e5),
      std::invalid_argument);
  }

  const Column column {Column::create(gas, 9.8, 6.4e6, good, 288.0, 1.0e5)};
  for (const double bad : {0.0, -1.0, infinity, not_a_number})
  {
    EXPECT_THROW(column.with_pressure_at(0.0, bad), std::invalid_argument);
  }
  EXPECT_THROW(
    column.with_pressure_at(not_a_number, 1.0e5), std::invalid_argument);
  // So high that the pressure is zero in double precision.
  EXPECT_THROW(column.with_pressure_at(1.0e8, 1.0e5), std::invalid_argument);

  // Above the height where a layer would pass absolute zero.
  const std::vector<Layer<double>> falling {{0.0, -6.5e-3}};
  const HydrostaticState<double> beyond {
    Column::create(gas, 9.8, 6.4e6, falling, 288.0, 1.0e5).state(50.0e3)};
  EXPECT_LT(beyond.molecular_scale_temperature, 0.0);
  EXPECT_TRUE(std::isnan(beyond.pressure));
  EXPECT_TRUE(std::isnan(column.state(not_a_number).pressure));
}

//------------------------------------------------------------------------------
// The Earth's atmosphere against the printed standard.
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
/// U.S. Standard Atmosphere 1976, Table I by geopotential altitude, pp. 50, 52,
/// 54, 58, 60, 62, 64 and 66. The standard truncates its pressures and rounds
/// its densities. In the last row its own arithmetic is two units off.
//------------------------------------------------------------------------------
TEST(EarthAtmosphereTests, GivesTheTableByGeopotentialAltitude)
{
  struct Row
  {
    double altitude;            // geopotential, m
    double temperature;         // molecular-scale, K
    double pressure;            // mantissa of the pressure in millibars
    double density;             // mantissa of the density in kg/m^3
    double pressure_exponent;
    double density_exponent;
  };
  const Row rows[] {
    {-5000.0, 320.650, 1.7768, 1.9305, 3, 0},
    {-1000.0, 294.650, 1.1392, 1.3470, 3, 0},
    {3000.0, 268.650, 7.0108, 9.0912, 2, -1},
    {16000.0, 216.650, 1.0287, 1.6542, 2, -1},
    {21000.0, 217.650, 4.6778, 7.4874, 1, -2},
    {24000.0, 220.650, 2.9304, 4.6267, 1, -2},
    {30000.0, 226.650, 1.1718, 1.8012, 1, -2},
    {36000.0, 239.850, 4.8431, 7.0344, 0, -3},
    {42000.0, 256.650, 2.1202, 2.8780, 0, -3},
    {49000.0, 270.650, 8.6162, 1.1090, -1, -3},
    {56000.0, 256.650, 3.5013, 4.7526, -1, -4},
    {65000.0, 231.450, 9.9220, 1.4934, -2, -4},
    {75000.0, 206.650, 2.0679, 3.4861, -2, -5},
    {84500.0, 187.650, 3.9814, 7.3914, -3, -6}};
  const PlanetaryAtmosphere<double> air {us_standard_atmosphere_1976<double>()};
  for (const Row& row : rows)
  {
    const AtmosphereState<double> state {air.state_at_altitude(
      geometric_altitude(Standard::effective_earth_radius, row.altitude))};
    EXPECT_NEAR(
      state.temperature * Standard::sea_level_molar_mass / state.molar_mass,
      row.temperature,
      1.0e-10) << row.altitude;
    const double pressure {
      state.pressure / (100.0 * std::pow(10.0, row.pressure_exponent))};
    EXPECT_GE(pressure, row.pressure - 0.1e-4) << row.altitude;
    EXPECT_LE(pressure, row.pressure + 1.0e-4) << row.altitude;
    EXPECT_NEAR(
      state.density / std::pow(10.0, row.density_exponent),
      row.density,
      row.altitude > 80.0e3 ? 2.0e-4 : 0.6e-4) << row.altitude;
  }
}

//------------------------------------------------------------------------------
/// Table I by geometric altitude, pp. 68 and 69, at heights that are not nodes:
/// T in K, p in millibars, rho in kg/m^3. The interpolation was built to stay
/// within 1 percent.
//------------------------------------------------------------------------------
TEST(EarthAtmosphereTests, StaysWithinOnePercentOfTheTableBetweenNodes)
{
  const double rows[][4] {
    {92.0, 186.96, 1.2887e-3, 2.393e-6},
    {99.0, 193.28, 3.7948e-4, 6.725e-7},
    {101.0, 197.16, 2.7192e-4, 4.695e-7},
    {104.0, 205.31, 1.6882e-4, 2.769e-7},
    {107.0, 217.63, 1.0751e-4, 1.643e-7},
    {111.0, 252.00, 6.2614e-5, 8.111e-8},
    {113.0, 276.00, 4.9570e-5, 5.811e-8},
    {116.0, 312.00, 3.6312e-5, 3.720e-8},
    {118.0, 336.00, 3.0144e-5, 2.847e-8},
    {121.0, 371.89, 2.3401e-5, 1.977e-8},
    {125.0, 417.23, 1.7354e-5, 1.291e-8},
    {127.0, 438.64, 1.5141e-5, 1.065e-8},
    {135.0, 516.59, 9.3568e-6, 5.465e-9},
    {142.0, 575.73, 6.5294e-6, 3.358e-9},
    {153.0, 654.20, 4.0054e-6, 1.761e-9},
    {161.0, 701.86, 2.9272e-6, 1.175e-9},
    {172.0, 756.71, 1.9817e-6, 7.178e-10},
    {190.0, 825.31, 1.1266e-6, 3.581e-10},
    {205.0, 867.26, 7.3942e-7, 2.160e-10},
    {220.0, 899.01, 5.0149e-7, 1.367e-10},
    {229.0, 914.24, 4.0230e-7, 1.058e-10}};
  const PlanetaryAtmosphere<double> air {us_standard_atmosphere_1976<double>()};
  for (const auto& [kilometres, temperature, millibars, density] : rows)
  {
    const AtmosphereState<double> state {
      air.state_at_altitude(1000.0 * kilometres)};
    EXPECT_LT(relative_difference(state.temperature, temperature), 0.006)
      << kilometres;
    EXPECT_LT(relative_difference(state.pressure, 100.0 * millibars), 0.0075)
      << kilometres;
    EXPECT_LT(relative_difference(state.density, density), 0.0095)
      << kilometres;
  }
}

//------------------------------------------------------------------------------
/// Tables II and III: gravity and pressure scale height as slopes of the
/// pressure, then number density, mean particle speed, collision frequency and
/// mean free path, pp. 77 and 91 (where the headings Z and H are exchanged).
/// Speed of sound, viscosity and kinematic viscosity, pp. 104, 112 and 114.
//------------------------------------------------------------------------------
TEST(EarthAtmosphereTests, GivesTheTablesOfMolecularAndTransportProperties)
{
  const PlanetaryAtmosphere<double> air {us_standard_atmosphere_1976<double>()};
  struct Molecular
  {
    double altitude;  // geometric, m
    double gravity;
    double scale_height;
    double number_density;
    double speed;
    double collision_frequency;
    double mean_free_path;
  };
  const Molecular molecular[] {
    {-1000.0, 9.8097, 8622.1, 2.8007e25, 464.09, 7.6934e9, 6.0324e-8},
    {60000.0, 9.6241, 7367.8, 6.4387e21, 424.93, 1.6195e6, 2.6239e-4}};
  for (const Molecular& row : molecular)
  {
    const AtmosphereState<double> state {air.state_at_altitude(row.altitude)};
    const double decay {-slope(
      [&](const double z) { return std::log(air.state_at_altitude(z).pressure); },
      row.altitude,
      20.0)};
    EXPECT_NEAR(
      decay * state.pressure / state.density, row.gravity, 0.6e-4);
    EXPECT_NEAR(1.0 / decay, row.scale_height, 0.06);
    const double number_density {
      state.density * Standard::standard_avogadro_constant / state.molar_mass};
    EXPECT_LT(relative_difference(number_density, row.number_density), 3.0e-5);
    const double speed {std::sqrt(8.0 * Standard::standard_molar_gas_constant *
      state.temperature / (pi * state.molar_mass))};
    EXPECT_NEAR(speed, row.speed, 0.006);
    EXPECT_LT(
      relative_difference(state.mean_free_path, row.mean_free_path), 2.0e-5);
    EXPECT_LT(
      relative_difference(speed / state.mean_free_path, row.collision_frequency),
      4.0e-5);
  }

  const double transport[][4] {
    // Geopotential m, m/s, Pa s, m^2/s.
    {7000.0, 312.27, 1.5610e-5, 2.6479e-5},
    {38000.0, 314.07, 1.5756e-5, 3.0376e-3},
    {60000.0, 314.07, 1.5756e-5, 5.4646e-2},
    {80000.0, 281.12, 1.3095e-5, 8.3402e-1}};
  for (const auto& [altitude, sound, viscosity, kinematic] : transport)
  {
    const AtmosphereState<double> state {air.state_at_altitude(
      geometric_altitude(Standard::effective_earth_radius, altitude))};
    EXPECT_NEAR(state.speed_of_sound, sound, 0.006);
    EXPECT_NEAR(state.dynamic_viscosity, viscosity, 0.07e-8);
    EXPECT_LT(
      relative_difference(state.dynamic_viscosity / state.density, kinematic),
      5.0e-5);
  }
  // Where the molar mass has begun to fall the printed viscosity belongs to the
  // molecular-scale temperature. That of the kinetic one is 3.3e-4 lower here.
  const AtmosphereState<double> high {air.state_at_altitude(
    geometric_altitude(Standard::effective_earth_radius, 84500.0))};
  EXPECT_NEAR(high.speed_of_sound, 274.61, 0.006);
  EXPECT_NEAR(
    air.gas().dynamic_viscosity(187.65), 1.2575e-5, 0.06e-8);
  EXPECT_NEAR(high.dynamic_viscosity / 1.2575e-5 - 1.0, -3.3e-4, 0.5e-4);
}

//------------------------------------------------------------------------------
/// The ground carries the weight of all the air: the integral of rho g over
/// every altitude is the pressure at sea level. The part above 86 km is 4e-6.
//------------------------------------------------------------------------------
TEST(EarthAtmosphereTests, TheGroundCarriesTheWeightOfTheAir)
{
  const PlanetaryAtmosphere<double> air {us_standard_atmosphere_1976<double>()};
  constexpr double r0 {Standard::effective_earth_radius};
  const auto weight = [&](const double z)
  {
    return air.state_at_altitude(z).density * 9.80665 *
      std::pow(r0 / (r0 + z), 2);
  };
  // The temperature has corners at the bases, so stop at each.
  double total {0.0};
  double lower {0.0};
  for (const double base :
    {11.0e3, 20.0e3, 32.0e3, 47.0e3, 51.0e3, 71.0e3})
  {
    const double upper {geometric_altitude(r0, base)};
    total += simpson(weight, lower, upper, 2000);
    lower = upper;
  }
  total += simpson(weight, lower, 86.0e3, 2000);
  const double joint {air.state_at_altitude(86.0e3).pressure};
  EXPECT_LT(relative_difference(total + joint, 101325.0), 1.0e-12);

  // The table above is not made hydrostatic. Its weight is right to 1e-3.
  const double upper_air {simpson(weight, 86.0e3, 1.0e6, 40000) +
    simpson(weight, 1.0e6, 6.0e6, 4000)};
  EXPECT_LT(relative_difference(upper_air, joint), 1.0e-3);
}

//------------------------------------------------------------------------------
/// Nothing jumps. In 25 m the pressure and density cannot change by more than
/// 25 m over the least scale height, 5.3 km, nor the temperature by more than
/// the steepest slope, 12 K/km.
//------------------------------------------------------------------------------
TEST(EarthAtmosphereTests, NoFieldJumpsAnywhere)
{
  const PlanetaryAtmosphere<double> air {us_standard_atmosphere_1976<double>()};
  AtmosphereState<double> below {air.state_at_altitude(-5000.0)};
  for (int i {1}; i <= 44200; ++i)
  {
    const double z {-5000.0 + 25.0 * i};
    const AtmosphereState<double> state {air.state_at_altitude(z)};
    ASSERT_LT(state.pressure, below.pressure) << z;
    ASSERT_LT(state.density, below.density) << z;
    ASSERT_GT(state.pressure / below.pressure, 1.0 - 25.0 / 5300.0) << z;
    ASSERT_GT(state.density / below.density, 1.0 - 25.0 / 5300.0) << z;
    ASSERT_LT(std::abs(state.temperature - below.temperature), 0.3001) << z;
    ASSERT_LE(state.molar_mass, below.molar_mass) << z;
    ASSERT_LT(below.molar_mass - state.molar_mass, 1.0e-5) << z;
    ASSERT_LT(
      std::abs(state.speed_of_sound / below.speed_of_sound - 1.0), 1.0e-3) << z;
    ASSERT_LT(
      state.mean_free_path / below.mean_free_path, 1.0 + 25.0 / 5000.0) << z;
    below = state;
  }
}

TEST(EarthAtmosphereTests, SinglePrecisionIsTheSameAir)
{
  const PlanetaryAtmosphere<double> air {us_standard_atmosphere_1976<double>()};
  const PlanetaryAtmosphere<float> single {us_standard_atmosphere_1976<float>()};
  for (int i {-5}; i <= 1100; ++i)
  {
    const float z {1000.0F * static_cast<float>(i)};
    const AtmosphereState<double> state {air.state_at_altitude(z)};
    const AtmosphereState<float> found {single.state_at_altitude(z)};
    // The exponent of the pressure reaches 13 at the joint.
    EXPECT_LT(relative_difference(found.pressure, state.pressure), 1.0e-5) << i;
    EXPECT_LT(relative_difference(found.density, state.density), 1.0e-5) << i;
    EXPECT_LT(
      relative_difference(found.temperature, state.temperature), 1.0e-6) << i;
    EXPECT_LT(
      relative_difference(found.speed_of_sound, state.speed_of_sound), 1.0e-6)
      << i;
    EXPECT_LT(
      relative_difference(found.mean_free_path, state.mean_free_path), 1.0e-5)
      << i;
  }
}

//------------------------------------------------------------------------------
// An atmosphere from any planet's data.
//------------------------------------------------------------------------------

namespace
{

/// Invented numbers of the size of those of Mars. Not a model of Mars.
constexpr double invented_radius {3380500.0};
constexpr double known_altitude {-2500.0};
constexpr double known_pressure {790.0};

HydrostaticLayers<double> invented_layers()
{
  const MixtureComponent<double> parts[] {
    {0.95, 0.0440095, 1.4}, {0.03, 0.0280134, 1.4}, {0.02, 0.039948, 5.0 / 3.0}};
  const VibrationalMode<double> modes[] {{960.0, 1.9}, {1918.0, 0.95}};
  const TemperaturePoint<double> points[] {
    {-8000.0, 238.0}, {2000.0, 214.0}, {28.0e3, 171.0}, {55.0e3, 146.0}};
  return HydrostaticLayers<double>::through_temperatures(
    PerfectGas<double>::from_composition(
      molar_gas_constant,
      avogadro_constant,
      parts,
      SutherlandViscosity<double>::from_reference(1.37e-5, 273.15, 222.0),
      4.6e-10).with_vibrational_modes(modes),
    3.7187,
    invented_radius,
    points,
    1.0).with_pressure_at(
      geopotential_altitude(invented_radius, known_altitude),
      known_pressure);
}

const std::vector<UpperAtmosphereNode<double>>& invented_nodes()
{
  static const std::vector<UpperAtmosphereNode<double>> nodes {
    {110.0e3, 138.0, 0.0432, 2.1e-8},
    {140.0e3, 175.0, 0.0405, 6.5e-10},
    {200.0e3, 205.0, 0.0310, 1.4e-11}};
  return nodes;
}

const std::vector<MolarMassPoint<double>>& invented_molar_masses()
{
  static const std::vector<MolarMassPoint<double>> points {
    {60.0e3, 0.0435}, {85.0e3, 0.0434}};
  return points;
}

PlanetaryAtmosphere<double> invented_atmosphere()
{
  return PlanetaryAtmosphere<double>::create(
    invented_layers(), invented_molar_masses(), 80.0e3, invented_nodes());
}

} // namespace

//------------------------------------------------------------------------------
/// A mean over two heights of one interval is the value half way: geometric for
/// a density that is exponential, arithmetic for the rest. The same rule holds
/// on every interval, through the joint and in the tail.
//------------------------------------------------------------------------------
TEST(PlanetaryAtmosphereTests, FieldsBetweenNodesAreTheirMeans)
{
  const PlanetaryAtmosphere<double> air {invented_atmosphere()};
  EXPECT_EQ(air.joint_altitude(), 80.0e3);
  EXPECT_EQ(air.last_node_altitude(), 200.0e3);
  const double intervals[][2] {
    {80.0e3, 110.0e3}, {110.0e3, 140.0e3}, {140.0e3, 200.0e3}, {200.0e3, 420.0e3}};
  for (const auto& [lower, upper] : intervals)
  {
    const AtmosphereState<double> below {air.state_at_altitude(lower)};
    const AtmosphereState<double> above {air.state_at_altitude(upper)};
    const AtmosphereState<double> middle {
      air.state_at_altitude(0.5 * (lower + upper))};
    EXPECT_LT(
      relative_difference(
        middle.density, std::sqrt(below.density * above.density)),
      1.0e-14);
    EXPECT_NEAR(
      middle.temperature, 0.5 * (below.temperature + above.temperature), 1.0e-12);
    EXPECT_NEAR(
      middle.molar_mass, 0.5 * (below.molar_mass + above.molar_mass), 1.0e-16);
  }
  for (const UpperAtmosphereNode<double>& node : invented_nodes())
  {
    const AtmosphereState<double> state {air.state_at_altitude(node.altitude)};
    EXPECT_EQ(state.temperature, node.temperature);
    EXPECT_EQ(state.molar_mass, node.molar_mass);
    EXPECT_EQ(state.density, node.density);
  }
  // The tail keeps the slope of the last interval.
  const AtmosphereState<double> top {air.state_at_altitude(200.0e3)};
  const AtmosphereState<double> tail {air.state_at_altitude(260.0e3)};
  EXPECT_LT(
    relative_difference(tail.density / top.density, 1.4e-11 / 6.5e-10), 1.0e-14);
  EXPECT_EQ(tail.temperature, 205.0);
  EXPECT_EQ(tail.molar_mass, 0.0310);
}

//------------------------------------------------------------------------------
/// The same type and the same checks as for the Earth: the pressure is right
/// where it was measured, the air carries its weight, and one gas law joins the
/// fields, whether the layers or the nodes answer.
//------------------------------------------------------------------------------
TEST(PlanetaryAtmosphereTests, AnotherPlanetNeedsDataAndNoCode)
{
  const PlanetaryAtmosphere<double> air {invented_atmosphere()};
  EXPECT_LT(
    relative_difference(
      air.state_at_altitude(known_altitude).pressure, known_pressure),
    1.0e-14);
  for (const double z : {-7.0e3, 0.0, 15.0e3, 41.0e3, 66.0e3, 79.0e3})
  {
    const AtmosphereState<double> state {air.state_at_altitude(z)};
    const double decline {-slope(
      [&](const double height) { return air.state_at_altitude(height).pressure; },
      z,
      50.0)};
    const double gravity {
      3.7187 * std::pow(invented_radius / (invented_radius + z), 2)};
    EXPECT_LT(relative_difference(decline, state.density * gravity), 1.0e-9)
      << z;
  }
  for (const double z : {-7.0e3, 30.0e3, 72.0e3, 80.0e3, 95.0e3, 170.0e3, 3.0e5})
  {
    const AtmosphereState<double> state {air.state_at_altitude(z)};
    const double specific_constant {molar_gas_constant / state.molar_mass};
    EXPECT_LT(
      relative_difference(
        state.pressure, state.density * specific_constant * state.temperature),
      1.0e-14) << z;
    EXPECT_LT(
      relative_difference(
        state.speed_of_sound * state.speed_of_sound,
        state.heat_capacity_ratio * specific_constant * state.temperature),
      1.0e-14) << z;
    EXPECT_EQ(
      state.heat_capacity_ratio, air.gas().heat_capacity_ratio(state.temperature));
  }
  // The bending vibration of the carbon dioxide stirs in the warmest air.
  EXPECT_GT(
    air.state_at_altitude(55.0e3).heat_capacity_ratio,
    air.state_at_altitude(-7.0e3).heat_capacity_ratio + 0.02);
}

//------------------------------------------------------------------------------
/// The molar mass below the joint: constant below the first point and above the
/// last, linear between. It moves the kinetic temperature and nothing else that
/// the layers fix.
//------------------------------------------------------------------------------
TEST(PlanetaryAtmosphereTests, MolarMassBelowTheJointMovesTheTemperatureAlone)
{
  const PlanetaryAtmosphere<double> air {invented_atmosphere()};
  const PlanetaryAtmosphere<double> mixed {PlanetaryAtmosphere<double>::create(
    invented_layers(), {}, 80.0e3, invented_nodes())};
  const double well_mixed {air.gas().molar_mass()};
  const double expected[][2] {
    {-7.0e3, 0.0435}, {59.0e3, 0.0435}, {60.0e3, 0.0435}, {70.0e3, 0.04346},
    {79.999e3, 0.043420004}};
  for (const auto& [z, molar_mass] : expected)
  {
    const AtmosphereState<double> state {air.state_at_altitude(z)};
    const AtmosphereState<double> reference {mixed.state_at_altitude(z)};
    EXPECT_NEAR(state.molar_mass, molar_mass, 1.0e-16) << z;
    EXPECT_EQ(reference.molar_mass, well_mixed) << z;
    EXPECT_EQ(state.pressure, reference.pressure) << z;
    EXPECT_EQ(state.density, reference.density) << z;
    EXPECT_LT(
      relative_difference(
        state.temperature / reference.temperature, molar_mass / well_mixed),
      1.0e-14) << z;
  }
  // A single point holds everywhere below the joint.
  const MolarMassPoint<double> point[] {{10.0e3, 0.0431}};
  const PlanetaryAtmosphere<double> uniform {PlanetaryAtmosphere<double>::create(
    invented_layers(), point, 80.0e3, invented_nodes())};
  for (const double z : {0.0, 10.0e3, 80.0e3})
  {
    EXPECT_EQ(uniform.state_at_altitude(z).molar_mass, 0.0431);
  }
}

//------------------------------------------------------------------------------
/// Dispersions: p and rho in proportion at every altitude, T, a and viscosity
/// untouched. Two multipliers make one. Zero is a vacuum.
//------------------------------------------------------------------------------
TEST(PlanetaryAtmosphereTests, DensityMultiplierIsAScaleAndNothingElse)
{
  const PlanetaryAtmosphere<double> air {us_standard_atmosphere_1976<double>()};
  const PlanetaryAtmosphere<double> dense {air.with_density_multiplier(1.3)};
  const PlanetaryAtmosphere<double> twice {dense.with_density_multiplier(0.7)};
  const PlanetaryAtmosphere<double> vacuum {air.with_density_multiplier(0.0)};
  for (const double z :
    {-3.0e3, 0.0, 11.0e3, 50.0e3, 85.9e3, 86.0e3, 140.0e3, 1.0e6, 1.6e6})
  {
    const AtmosphereState<double> state {air.state_at_altitude(z)};
    const AtmosphereState<double> scaled {dense.state_at_altitude(z)};
    EXPECT_LT(
      relative_difference(scaled.pressure, 1.3 * state.pressure), 1.0e-15);
    EXPECT_LT(
      relative_difference(scaled.density, 1.3 * state.density), 1.0e-15);
    EXPECT_LT(
      relative_difference(1.3 * scaled.mean_free_path, state.mean_free_path),
      1.0e-15);
    EXPECT_EQ(scaled.temperature, state.temperature);
    EXPECT_EQ(scaled.molar_mass, state.molar_mass);
    EXPECT_EQ(scaled.speed_of_sound, state.speed_of_sound);
    EXPECT_EQ(scaled.dynamic_viscosity, state.dynamic_viscosity);
    EXPECT_LT(
      relative_difference(
        twice.state_at_altitude(z).density, 0.91 * state.density),
      1.0e-15);
    const AtmosphereState<double> empty {vacuum.state_at_altitude(z)};
    EXPECT_EQ(empty.pressure, 0.0);
    EXPECT_EQ(empty.density, 0.0);
    EXPECT_EQ(empty.temperature, state.temperature);
    EXPECT_EQ(empty.speed_of_sound, state.speed_of_sound);
    EXPECT_EQ(empty.mean_free_path, infinity);
  }
  for (const double bad : {-1.0e-9, infinity, not_a_number})
  {
    EXPECT_THROW(air.with_density_multiplier(bad), std::invalid_argument);
  }
}

TEST(PlanetaryAtmosphereTests, DataThatCannotBeAnAtmosphereAreRefused)
{
  using Air = PlanetaryAtmosphere<double>;
  using Node = UpperAtmosphereNode<double>;
  const HydrostaticLayers<double> layers {invented_layers()};
  const auto with_nodes = [&](const std::vector<Node>& nodes)
  {
    return Air::create(layers, {}, 80.0e3, nodes);
  };
  const Node good {110.0e3, 138.0, 0.0432, 2.1e-8};
  EXPECT_NO_THROW(with_nodes({good}));
  EXPECT_THROW(with_nodes({}), std::invalid_argument);

  // 47 nodes with the joint fill the table, 48 do not fit.
  std::vector<Node> many;
  for (int i {1}; i <= 47; ++i)
  {
    many.push_back({80.0e3 + 1.0e3 * i, 140.0, 0.043, 1.0e-7 * std::exp(-0.1 * i)});
  }
  EXPECT_EQ(with_nodes(many).last_node_altitude(), 127.0e3);
  many.push_back({128.0e3, 140.0, 0.043, 1.0e-12});
  EXPECT_THROW(with_nodes(many), std::invalid_argument);

  // One wrong field at a time, first in the first node, then in a later one.
  const double joint_density {
    with_nodes({good}).state_at_altitude(80.0e3).density};
  const Node wrong[] {
    {80.0e3, 138.0, 0.0432, 2.1e-8},
    {110.0, 138.0, 0.0432, 2.1e-8},
    {infinity, 138.0, 0.0432, 2.1e-8},
    {not_a_number, 138.0, 0.0432, 2.1e-8},
    {110.0e3, 0.0, 0.0432, 2.1e-8},
    {110.0e3, -135.0, 0.0432, 2.1e-8},
    {110.0e3, infinity, 0.0432, 2.1e-8},
    {110.0e3, not_a_number, 0.0432, 2.1e-8},
    {110.0e3, 138.0, 43.2, 2.1e-8},
    {110.0e3, 138.0, 0.0, 2.1e-8},
    {110.0e3, 138.0, not_a_number, 2.1e-8},
    {110.0e3, 138.0, 0.0432, 0.0},
    {110.0e3, 138.0, 0.0432, joint_density},
    {110.0e3, 138.0, 0.0432, -2.1e-8},
    {110.0e3, 138.0, 0.0432, not_a_number}};
  for (const Node& node : wrong)
  {
    EXPECT_THROW(with_nodes({node}), std::invalid_argument);
    EXPECT_THROW(
      with_nodes({{90.0e3, 139.0, 0.0433, 5.0e-7}, node}),
      std::invalid_argument);
  }

  const auto with_molar_masses = [&](
    const std::vector<MolarMassPoint<double>>& points)
  {
    return Air::create(layers, points, 80.0e3, invented_nodes());
  };
  EXPECT_NO_THROW(with_molar_masses(invented_molar_masses()));
  std::vector<MolarMassPoint<double>> crowd;
  for (int i {0}; i < 16; ++i)
  {
    crowd.push_back({1.0e3 * i, 0.0435});
  }
  EXPECT_NO_THROW(with_molar_masses(crowd));
  crowd.push_back({17.0e3, 0.0435});
  EXPECT_THROW(with_molar_masses(crowd), std::invalid_argument);
  const std::vector<std::vector<MolarMassPoint<double>>> bad_points {
    {{60.0e3, 43.5}},
    {{60.0e3, 0.0}},
    {{60.0e3, not_a_number}},
    {{not_a_number, 0.0435}},
    {{-infinity, 0.0435}},
    {{60.0e3, 0.0435}, {60.0e3, 0.0434}},
    {{60.0e3, 0.0435}, {50.0e3, 0.0434}}};
  for (const std::vector<MolarMassPoint<double>>& points : bad_points)
  {
    EXPECT_THROW(with_molar_masses(points), std::invalid_argument);
  }

  // A joint where the layers have no air.
  for (const double joint : {not_a_number, infinity, -infinity})
  {
    EXPECT_THROW(
      Air::create(layers, {}, joint, invented_nodes()), std::invalid_argument);
  }
  const Layer<double> falling[] {{0.0, -6.5e-3}};
  const HydrostaticLayers<double> cold {HydrostaticLayers<double>::create(
    gas_with(0.029, 1.4), 9.8, 6.4e6, falling, 288.0, 1.0e5)};
  EXPECT_THROW(
    Air::create(cold, {}, 80.0e3, invented_nodes()), std::invalid_argument);
}

//------------------------------------------------------------------------------
/// A simulation that has gone wrong must see it.
//------------------------------------------------------------------------------
TEST(PlanetaryAtmosphereTests, AnAltitudeThatIsNotANumberGivesNoAir)
{
  const PlanetaryAtmosphere<double> air {us_standard_atmosphere_1976<double>()};
  const AtmosphereState<double> lost {air.state_at_altitude(not_a_number)};
  EXPECT_TRUE(std::isnan(lost.temperature));
  EXPECT_TRUE(std::isnan(lost.pressure));
  EXPECT_TRUE(std::isnan(lost.density));
  EXPECT_TRUE(std::isnan(lost.speed_of_sound));
  const AtmosphereState<double> far {air.state_at_altitude(infinity)};
  EXPECT_EQ(far.density, 0.0);
  EXPECT_EQ(far.temperature, 1000.0);
}

} // namespace Atmosphere
} // namespace GoogleUnitTests
