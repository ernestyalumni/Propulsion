//------------------------------------------------------------------------------
// Aerodynamic loads along a vehicle. The mathematics is in
// documents/derivations/StripAerodynamics.md. The Rust module has its own
// tests; these reach the same truths by other routes: conservation laws,
// differential equations, test particles, mirror images and similarity.
//------------------------------------------------------------------------------
#include "Aerodynamics/AxialForce.h"
#include "Aerodynamics/Blending.h"
#include "Aerodynamics/BodyLoads.h"
#include "Aerodynamics/Coefficients.h"
#include "Aerodynamics/CompressibleFlow.h"
#include "Aerodynamics/Environment.h"
#include "Aerodynamics/Flap.h"
#include "Aerodynamics/FreeMolecular.h"
#include "Aerodynamics/GridFin.h"
#include "Aerodynamics/Newtonian.h"
#include "Aerodynamics/NewtonianPanels.h"
#include "Aerodynamics/SlenderBody.h"
#include "Aerodynamics/StagnationHeating.h"
#include "Aerodynamics/Strip.h"

#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Earth.h"
#include "Atmosphere/Gas.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

using namespace Aerodynamics;
using Algebra::FixedSize::add;
using Algebra::FixedSize::add_scaled;
using Algebra::FixedSize::cross;
using Algebra::FixedSize::dot;
using Algebra::FixedSize::matrix_vector_product;
using Algebra::FixedSize::norm;
using Algebra::FixedSize::quaternion_from_axis_angle;
using Algebra::FixedSize::rotation_matrix;
using Algebra::FixedSize::scale;
using Algebra::FixedSize::subtract;
using Atmosphere::AtmosphereState;

using Vector = Algebra::FixedSize::Vector3<double>;
using Load = AerodynamicLoad<double>;
using Body = BodyAerodynamics<double>;
using Strip = AerodynamicStrip<double>;
using Surroundings = AerodynamicEnvironment<double>;

// A kernel reads all of these.
static_assert(std::is_trivially_copyable_v<BodyAerodynamics<float>>);
static_assert(std::is_trivially_copyable_v<AerodynamicStrip<float>>);
static_assert(std::is_trivially_copyable_v<FlapSurface<float>>);
static_assert(std::is_trivially_copyable_v<GridFin<float>>);
static_assert(std::is_trivially_copyable_v<EndFace<float>>);
static_assert(std::is_trivially_copyable_v<EngineExhaust<float>>);
static_assert(std::is_trivially_copyable_v<AerodynamicEnvironment<float>>);
static_assert(std::is_trivially_copyable_v<StagnationPoint<float>>);
static_assert(std::is_trivially_copyable_v<Triangle<float>>);
static_assert(std::is_aggregate_v<BodyAerodynamics<double>>);

namespace
{

constexpr double pi {std::numbers::pi};

/// Air of 220 K with a mean free path in m, about 6.6e-8 at sea level, and a
/// wall at 400 K.
Surroundings air_with_mean_free_path(const double mean_free_path)
{
  const double density {1.2 * 6.6e-8 / mean_free_path};
  const double gas_constant {Atmosphere::molar_gas_constant / 0.0289644};
  return Surroundings::create(
    AtmosphereState<double> {
      220.0,
      density * gas_constant * 220.0,
      density,
      0.0289644,
      1.4,
      std::sqrt(1.4 * gas_constant * 220.0),
      1.44e-5,
      mean_free_path},
    400.0);
}

/// Mach number and mean free path so that every law and every blend is visited
/// by a body of a few metres.
struct Regime
{
  double mach;
  double mean_free_path;
};

constexpr std::array<Regime, 10> regimes {{
  {0.2, 6.6e-8}, {0.6, 6.6e-8}, {0.97, 1.0e-7}, {1.6, 1.0e-6}, {3.7, 1.0e-6},
  {8.0, 1.0e-5}, {12.0, 3.0e-4}, {20.0, 0.1}, {25.0, 9.0}, {25.0, 1.0e4}}};

Body starship_like_body()
{
  return Body::create(
    9.0, 50.0, AerodynamicCoefficients<double>::published());
}

/// Deterministic numbers for sweeps that have no natural order.
class Draws
{
public:

  explicit Draws(const unsigned seed):
    engine_ {seed}
  {}

  double between(const double low, const double high)
  {
    return std::uniform_real_distribution<double> {low, high}(engine_);
  }

  Vector direction()
  {
    const double x {between(-1.0, 1.0)};
    const double angle {between(0.0, 2.0 * pi)};
    const double r {std::sqrt(1.0 - x * x)};
    return Vector {{x, r * std::cos(angle), r * std::sin(angle)}};
  }

private:

  std::mt19937_64 engine_;
};

void expect_close(const Vector& a, const Vector& b, const double tolerance)
{
  for (int i {0}; i < 3; ++i)
  {
    EXPECT_NEAR(a[i], b[i], tolerance) << "component " << i;
  }
}

/// Coefficients of potential flow: neither separation nor suction.
AerodynamicCoefficients<double> without_separation()
{
  auto coefficients = AerodynamicCoefficients<double>::published();
  const std::vector<double> zero {0.0};
  const auto nothing = CoefficientTable<double>::from_knots(zero, zero);
  coefficients.subcritical_crossflow_drag = nothing;
  coefficients.supercritical_crossflow_drag = nothing;
  coefficients.base_suction = nothing;
  return coefficients;
}

/// The mirror image in the plane x = 0, of a polar vector.
Vector reflected(const Vector& a)
{
  return Vector {{-a[0], a[1], a[2]}};
}

/// The same of an axial vector, such as a moment or a hinge axis.
Vector reflected_axial(const Vector& a)
{
  return Vector {{a[0], -a[1], -a[2]}};
}

} // namespace

//------------------------------------------------------------------------------
// Stagnation pressure
//------------------------------------------------------------------------------

/// The state behind the shock from conservation of mass, momentum and energy,
/// then dp / p = -gamma M dM / (1 + (gamma - 1) M^2 / 2) to rest, integrated.
/// Nothing of eq. (5) is used.
TEST(AerodynamicsTests, StagnationPressureFollowsFromTheConservationLaws)
{
  for (const double gamma : {1.29, 1.4, 5.0 / 3.0})
  {
    for (const double mach : {0.3, 0.9, 1.4, 3.0, 12.0})
    {
      double behind {mach};
      double pressure {1.0};
      if (mach > 1.0)
      {
        // Units of p = 1 and rho = 1: u = M sqrt(gamma). Mass, momentum and
        // energy leave a quadratic in the speed behind; one root is u itself.
        const double u {mach * std::sqrt(gamma)};
        const double momentum {1.0 + u * u};
        const double enthalpy {gamma / (gamma - 1.0) + 0.5 * u * u};
        // enthalpy = gamma / (gamma - 1) (momentum / u - w) w + w^2 / 2
        const double g {gamma / (gamma - 1.0)};
        const double w {enthalpy / (g - 0.5) / u};
        pressure = momentum - u * w;
        behind = w / std::sqrt(gamma * pressure * w / u);
        EXPECT_NEAR(
          g * pressure * w / u + 0.5 * w * w, enthalpy, 1.0e-12 * enthalpy);
      }
      const auto rate = [&](const double x)
      {
        return gamma * x / (1.0 + 0.5 * (gamma - 1.0) * x * x);
      };
      // Simpson's rule.
      constexpr int steps {2000};
      const double h {behind / steps};
      double logarithm {rate(0.0) + rate(behind)};
      for (int i {1}; i < steps; ++i)
      {
        logarithm += (i % 2 == 1 ? 4.0 : 2.0) * rate(i * h);
      }
      const double total {pressure * std::exp(logarithm * h / 3.0)};
      const double expected {(total - 1.0) / (0.5 * gamma * mach * mach)};
      EXPECT_NEAR(
        stagnation_pressure_coefficient(mach, gamma),
        expected,
        1.0e-11 * expected) << gamma << " " << mach;
    }
  }
}

TEST(AerodynamicsTests, StagnationPressureIsMonotonicAndSmoothAtItsJoints)
{
  for (const double gamma : {1.2, 1.4, 5.0 / 3.0})
  {
    double previous {stagnation_pressure_coefficient(0.0, gamma)};
    EXPECT_EQ(previous, 1.0);
    for (int i {1}; i <= 4000; ++i)
    {
      const double next {stagnation_pressure_coefficient(0.005 * i, gamma)};
      EXPECT_GT(next, previous) << gamma << " " << 0.005 * i;
      previous = next;
    }
    // The entropy of a weak shock is of third order, so the slope is continuous
    // at Mach 1 too.
    for (const double joint : {series_mach, 1.0})
    {
      const double h {1.0e-5};
      const double below {(stagnation_pressure_coefficient(joint - h, gamma) -
        stagnation_pressure_coefficient(joint - 2.0 * h, gamma)) / h};
      const double above {(stagnation_pressure_coefficient(joint + 2.0 * h,
        gamma) - stagnation_pressure_coefficient(joint + h, gamma)) / h};
      EXPECT_NEAR(below, above, 1.0e-3 * above) << gamma << " " << joint;
    }
  }
}

/// Below Mach 1 the same pressure without cancellation: P - 1 =
/// expm1(gamma / (gamma - 1) log1p((gamma - 1) M^2 / 2)). The series that takes
/// over at Mach 0.1 has to agree to round-off.
TEST(AerodynamicsTests, TheSeriesForSlowFlowKeepsAllDigits)
{
  for (const double gamma : {1.2, 1.29, 1.4, 5.0 / 3.0})
  {
    for (const double mach : {1.0e-6, 1.0e-3, 0.03, 0.07, 0.0999, 0.1001, 0.5})
    {
      const double rise {std::expm1(gamma / (gamma - 1.0) *
        std::log1p(0.5 * (gamma - 1.0) * mach * mach))};
      EXPECT_NEAR(stagnation_pressure_coefficient(mach, gamma),
        rise / (0.5 * gamma * mach * mach),
        mach < 0.1 ? 1.5e-11 : 1.0e-13) << gamma << " " << mach;
    }
  }
}

//------------------------------------------------------------------------------
// Newtonian flow
//------------------------------------------------------------------------------

/// I_0 and I_1 are the integrals of (c + b cos theta)_+^2 and of the same times
/// cos theta. Hence d I_0 / d b = 2 int (...)_+ cos theta = d I_1 / d c, and
/// both are homogeneous of degree 2. With I_0(1, 0) = 2 pi that fixes them.
TEST(AerodynamicsTests, CircumferenceIntegralsHaveACommonPotential)
{
  const auto first = [](const double c, const double b)
  {
    return circumference_integrals(c, b).plain;
  };
  const auto second = [](const double c, const double b)
  {
    return circumference_integrals(c, b).cosine_per_crossflow * b;
  };
  const double h {1.0e-5};
  for (const double c : {-2.0, -0.99, -0.5, 0.0, 0.3, 0.98, 1.5})
  {
    const double b {1.0};
    const double mixed_1 {(first(c, b + h) - first(c, b - h)) / (2.0 * h)};
    const double mixed_2 {(second(c + h, b) - second(c - h, b)) / (2.0 * h)};
    EXPECT_NEAR(mixed_1, mixed_2, 1.0e-7) << c;
    const double slope {(first(c + h, b) - first(c - h, b)) / (2.0 * h)};
    EXPECT_NEAR(c * slope + b * mixed_1, 2.0 * first(c, b), 1.0e-7) << c;
    EXPECT_NEAR(first(3.0 * c, 3.0 * b), 9.0 * first(c, b), 1.0e-13);
    EXPECT_NEAR(second(3.0 * c, 3.0 * b), 9.0 * second(c, b), 1.0e-13);
  }
  EXPECT_NEAR(first(1.0, 0.0), 2.0 * pi, 1.0e-15);
  // Lit and dark halves: (c + b cos)^2 is the same at (-c, theta + pi).
  for (const double c : {0.1, 0.4, 0.9})
  {
    EXPECT_NEAR(first(c, 1.0) + first(-c, 1.0),
      pi * (2.0 * c * c + 1.0), 1.0e-14);
    EXPECT_NEAR(second(c, 1.0) - second(-c, 1.0), 2.0 * pi * c, 1.0e-14);
  }
}

/// The force and the moment of a strip as integrals of -p n dA over its wall
/// and of r x dF, for the Newtonian pressure of eq. (4).
TEST(AerodynamicsTests, AStripIsTheIntegralOfItsPressure)
{
  // Gauss's three points in x are exact for the cubic in the moment.
  const double offset {std::sqrt(0.6)};
  const std::array<double, 3> nodes {-offset, 0.0, offset};
  const std::array<double, 3> weights {5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0};
  constexpr int sides {20000};
  const double density {0.3};
  const double coefficient {1.7};
  int partly_lit {0};
  for (const double slope : {-1.9, -0.6, -0.1, 0.0, 0.35, 1.2})
  {
    const Strip strip {Strip::create(12.0, 2.0, 2.0, slope)};
    for (const double degrees : {0.0, 12.0, 47.0, 90.0, 133.0, 171.0})
    {
      const double angle {degrees * pi / 180.0};
      const Vector velocity {{
        900.0 * std::cos(angle),
        -720.0 * std::sin(angle),
        540.0 * std::sin(angle)}};
      const double along {-slope * velocity[0]};
      partly_lit += std::abs(along) < std::hypot(velocity[1], velocity[2]);
      Load expected {Load::zero()};
      for (int i {0}; i < sides; ++i)
      {
        const double phi {2.0 * pi * i / sides};
        const Vector area {{-slope, std::cos(phi), std::sin(phi)}};
        const double normal_speed {
          std::max(dot(velocity, area), 0.0) / std::hypot(1.0, slope)};
        const double pressure {
          0.5 * density * coefficient * normal_speed * normal_speed};
        for (std::size_t k {0}; k < 3; ++k)
        {
          const double xi {0.5 * strip.length * nodes[k]};
          const double r {strip.radius + slope * xi};
          const Vector force {scale(area, -pressure * r *
            (2.0 * pi / sides) * strip.length * weights[k])};
          const Vector arm {{xi, r * std::cos(phi), r * std::sin(phi)}};
          expected = expected.add(Load {force, cross(arm, force)});
        }
      }
      const Load load {strip.pressure_load(
        newtonian_strip_force(strip, velocity, density, coefficient))};
      const double size {0.5 * density * coefficient * 8.1e5 * 8.0};
      expect_close(load.force, expected.force, 1.0e-9 * size);
      expect_close(load.moment, expected.moment, 2.0e-9 * size);
    }
  }
  EXPECT_GT(partly_lit, 12);
}

/// The divergence theorem on the triangles: the area vectors of a closed
/// surface add up to nothing and its volume comes out positive, so every
/// triangle is there once and turns outward.
TEST(AerodynamicsTests, TriangulatedSurfacesAreClosedAndTurnOutward)
{
  const std::array<double, 4> stations {-1.0, 2.0, 3.5, 6.0};
  for (const std::array<double, 4>& radii : {
    std::array<double, 4> {1.0, 2.0, 1.5, 0.0},
    std::array<double, 4> {0.0, 2.0, 2.0, 0.7}})
  {
    constexpr int sides {37};
    const auto triangles = triangulate_body_of_revolution<double>(
      stations, radii, sides);
    Vector area {{0.0, 0.0, 0.0}};
    double volume {0.0};
    for (const Triangle<double>& triangle : triangles)
    {
      const auto& [a, b, c] = triangle.corners;
      const Vector vector {scale(cross(subtract(b, a), subtract(c, a)), 0.5)};
      area = add(area, vector);
      volume += dot(a, vector) / 3.0;
    }
    double expected {0.0};
    for (std::size_t i {0}; i < 3; ++i)
    {
      expected += (stations[i + 1] - stations[i]) / 3.0 *
        (radii[i] * radii[i] + radii[i] * radii[i + 1] +
        radii[i + 1] * radii[i + 1]);
    }
    // A regular polygon in a circle of radius 1.
    expected *= 0.5 * sides * std::sin(2.0 * pi / sides);
    expect_close(area, Vector {{0.0, 0.0, 0.0}}, 1.0e-13);
    EXPECT_NEAR(volume, expected, 1.0e-12 * expected);
    // Pressure that is the same everywhere: lit from both sides in turn, a
    // closed surface has equal silhouettes.
    const Vector wind {{0.36, 0.48, 0.8}};
    double front {0.0};
    double back {0.0};
    for (const Triangle<double>& triangle : triangles)
    {
      const auto& [a, b, c] = triangle.corners;
      const double shown {
        0.5 * dot(wind, cross(subtract(b, a), subtract(c, a)))};
      (shown > 0.0 ? front : back) += std::abs(shown);
    }
    EXPECT_NEAR(front, back, 1.0e-12 * front);
  }
}

/// The triangles against the strips: a cone, a cylinder and a boat tail, at
/// angles that leave each partly in the shadow. A polygon of N sides has an
/// error of 1/N^2.
TEST(AerodynamicsTests, TrianglesApproachTheStrips)
{
  const std::array<double, 4> stations {0.0, 3.0, 9.0, 13.0};
  const std::array<double, 4> radii {1.2, 2.0, 2.0, 0.0};
  const double density {0.05};
  const double coefficient {1.8};
  for (const double degrees : {10.0, 55.0, 100.0, 165.0})
  {
    const double angle {degrees * pi / 180.0};
    const Vector velocity {{2000.0 * std::cos(angle),
      -1200.0 * std::sin(angle), 1600.0 * std::sin(angle)}};
    Load strips {Load::zero()};
    for (const Strip& strip : strips_along_profile<double>(stations, radii))
    {
      strips = strips.add(strip.pressure_load(newtonian_strip_force(
        strip, velocity, density, coefficient)).about_origin(strip.station));
    }
    // The triangles close the body with a disc at the flat end. It is lit when
    // the body flies tail first.
    const double onto {std::max(-velocity[0], 0.0)};
    strips.force[0] +=
      0.5 * density * coefficient * onto * onto * pi * 1.2 * 1.2;
    double previous {0.0};
    for (const int sides : {90, 180, 360})
    {
      const auto triangles = triangulate_body_of_revolution<double>(
        stations, radii, sides);
      const Load load {newtonian_surface_load(triangles.data(),
        static_cast<int>(triangles.size()), velocity, density, coefficient)};
      const double error {
        norm(subtract(load.force, strips.force)) / norm(strips.force) +
        norm(subtract(load.moment, strips.moment)) / norm(strips.moment)};
      EXPECT_LT(error, 30.0 / (sides * sides)) << degrees << " " << sides;
      if (previous > 0.0)
      {
        EXPECT_NEAR(previous / error, 4.0, 1.0) << degrees << " " << sides;
      }
      previous = error;
    }
  }
}

//------------------------------------------------------------------------------
// Slender bodies and the axial force
//------------------------------------------------------------------------------

/// The air in a plane that the body crosses gains the momentum rho S W per
/// length at the rate -u d/dx. The force density f = rho u d(S W)/dx and its
/// moment are integrated for a parabolic nose that also turns, and compared
/// with strips: exact in the force for any number, second order in the moment.
TEST(AerodynamicsTests, PotentialForceIsTheMomentumOfTheDisplacedAir)
{
  const double density {0.7};
  const Vector velocity {{180.0, 6.0, 11.0}};
  const Vector rate {{0.0, 0.31, -0.17}};
  const auto radius = [](const double x) {return 2.0 * (1.0 - x * x / 64.0);};
  const auto momentum = [&](const double x)
  {
    const Vector v {rigid_body_flow(velocity, rate, x).velocity};
    return scale(Vector {{0.0, v[1], v[2]}}, pi * radius(x) * radius(x));
  };
  // Integration by parts: int x dG = [x G] - int G dx, with the lever of the
  // axial push added, r r' f.
  constexpr int steps {4000};
  Vector force {{0.0, 0.0, 0.0}};
  Vector first_moment {{0.0, 0.0, 0.0}};
  for (int i {0}; i < steps; ++i)
  {
    const double x {8.0 * (i + 0.5) / steps};
    const Vector change {subtract(
      momentum(8.0 * (i + 1.0) / steps), momentum(8.0 * i / steps))};
    const Vector f {scale(change, density * velocity[0])};
    force = add(force, f);
    const double push {radius(x) * -4.0 * x / 64.0};
    first_moment = add_scaled(first_moment, x + push, f);
  }
  const Vector moment {cross(Vector {{1.0, 0.0, 0.0}}, first_moment)};

  double previous_error {0.0};
  for (const int count : {4, 8, 16, 32})
  {
    Load total {Load::zero()};
    for (int i {0}; i < count; ++i)
    {
      const double aft {8.0 * i / count};
      const double forward {8.0 * (i + 1) / count};
      const Strip strip {Strip::between(
        aft, radius(aft), forward, radius(forward))};
      total = total.add(strip.pressure_load(potential_strip_force(
        strip,
        rigid_body_flow(velocity, rate, strip.station),
        density,
        1.0)).about_origin(strip.station));
    }
    expect_close(total.force, force, 1.0e-9 * norm(force));
    const double error {norm(subtract(total.moment, moment)) / norm(moment)};
    if (previous_error > 0.0)
    {
      EXPECT_NEAR(previous_error / error, 4.0, 0.4) << count;
    }
    previous_error = error;
  }
  EXPECT_LT(previous_error, 1.0e-3);
}

/// Without friction, suction and separation the air of an incompressible flow
/// gets only the crossflow energy of the wake, u S_b rho W^2 / 2 per second.
/// This joins (12), (13), the first value of P in (17), and their signs.
TEST(AerodynamicsTests, PotentialFlowSpendsItsWorkOnTheWake)
{
  const Body body {Body::create(3.0, 30.0, without_separation())};
  const Surroundings air {air_with_mean_free_path(6.6e-8)};
  const std::array<double, 4> stations {0.0, 20.0, 25.0, 30.0};
  const std::array<double, 4> radii {1.5, 1.5, 1.1, 0.0};
  double previous {0.0};
  for (const double alpha : {0.08, 0.04, 0.02})
  {
    // So slow that P has its first value: at Mach 1e-3 it is already off by
    // 2e-5, as much as the terms of order alpha^2 at 0.01 rad.
    const double speed {0.003};
    const Vector velocity {{
      speed * std::cos(alpha), 0.0, speed * std::sin(alpha)}};
    double power {0.0};
    for (const Strip& strip :
      strips_along_profile<double>(stations, radii))
    {
      const Load load {body.strip_load(
        strip, LocalFlow<double>::uniform(velocity), air)};
      // The friction of a cylinder of the same r L is that of the strip.
      const Load friction {body.strip_load(
        Strip::create(0.0, strip.length, strip.radius, 0.0),
        LocalFlow<double>::uniform(velocity),
        air)};
      power -= dot(subtract(load.force, friction.force), velocity);
    }
    const double wake {0.5 * air.atmosphere.density * pi * 2.25 *
      velocity[0] * velocity[2] * velocity[2]};
    const double error {std::abs(power / wake - 1.0)};
    EXPECT_LT(error, 0.3 * alpha * alpha) << alpha;
    if (previous > 0.0)
    {
      EXPECT_NEAR(previous / error, 4.0, 0.3);
    }
    previous = error;
  }
}

/// The lateral force is the momentum left behind per second, rho |u| kappa S W
/// of the end that trails, whatever the shape of the end that leads: (14) and
/// (12) have to give a blunt cylinder what they give a pointed one, and a body
/// that closes to a point behind gets nothing, nose first or tail first.
TEST(AerodynamicsTests, TheWakeDoesNotKnowTheShapeOfTheNose)
{
  const Body body {Body::create(3.0, 30.0, without_separation())};
  const Surroundings air {air_with_mean_free_path(6.6e-8)};
  const auto lateral = [&](const double aft_radius, const double nose_radius,
    const Vector& velocity)
  {
    const std::array<double, 4> stations {0.0, 8.0, 22.0, 30.0};
    const std::array<double, 4> radii {aft_radius, 1.5, 1.5, nose_radius};
    Vector total {{0.0, 0.0, 0.0}};
    for (const Strip& strip : strips_along_profile<double>(stations, radii))
    {
      total = add(total, body.strip_load(
        strip, LocalFlow<double>::uniform(velocity), air).force);
    }
    for (const auto& [station, radius, facing] : {
      std::tuple {0.0, aft_radius, Facing::Aft},
      std::tuple {30.0, nose_radius, Facing::Forward}})
    {
      if (radius > 0.0)
      {
        total = add(total, body.end_face_load(
          EndFace<double>::create(station, radius, facing), velocity,
          EngineExhaust<double>::none(), air).force);
      }
    }
    return total;
  };
  for (const double alpha : {0.1, 0.8})
  {
    const Vector forward {{200.0 * std::cos(alpha), -120.0 * std::sin(alpha),
      160.0 * std::sin(alpha)}};
    const Vector backward {reflected(forward)};
    const double momentum {air.atmosphere.density * forward[0] *
      std::cos(0.5 * alpha) * pi * 2.25};
    for (const double nose : {0.0, 0.7, 1.5})
    {
      const Vector force {lateral(1.5, nose, forward)};
      EXPECT_NEAR(force[1], -momentum * forward[1], 1.0e-11 * momentum * 200.0);
      EXPECT_NEAR(force[2], -momentum * forward[2], 1.0e-11 * momentum * 200.0);
      const Vector closing {lateral(nose, 0.0, backward)};
      EXPECT_NEAR(closing[1], 0.0, 1.0e-11 * momentum * 200.0);
      EXPECT_NEAR(closing[2], 0.0, 1.0e-11 * momentum * 200.0);
    }
  }
}

/// The velocity of a point of a turning body is V + omega x r, and the air
/// resists the turning: a body that pitches or yaws about its middle in axial
/// flight, in every regime, loses energy to it.
TEST(AerodynamicsTests, TurningIsDampedAboutBothAxes)
{
  const Vector omega {{0.3, -0.7, 1.1}};
  const Vector origin {{50.0, 3.0, -4.0}};
  const LocalFlow<double> there {rigid_body_flow(origin, omega, 12.0)};
  expect_close(there.velocity,
    add(origin, cross(omega, Vector {{12.0, 0.0, 0.0}})), 1.0e-14);
  const Vector ahead {rigid_body_flow(origin, omega, 13.0).velocity};
  expect_close(there.velocity_gradient, subtract(ahead, there.velocity),
    1.0e-13);

  const Body body {starship_like_body()};
  const std::array<double, 5> stations {0.0, 12.0, 24.0, 37.0, 50.0};
  const std::array<double, 5> radii {4.5, 4.5, 4.5, 4.5, 0.0};
  for (const Regime& regime : regimes)
  {
    const Surroundings air {air_with_mean_free_path(regime.mean_free_path)};
    const double speed {regime.mach * air.atmosphere.speed_of_sound};
    for (const int axis : {1, 2})
    {
      Vector rate {{0.0, 0.0, 0.0}};
      rate[axis] = 1.0e-3 * speed / 50.0;
      // The origin moves so that station 20 flies straight ahead.
      const Vector velocity {subtract(Vector {{speed, 0.0, 0.0}},
        cross(rate, Vector {{20.0, 0.0, 0.0}}))};
      Load total {Load::zero()};
      for (const Strip& strip : strips_along_profile<double>(stations, radii))
      {
        total = total.add(body.strip_load(
          strip, rigid_body_flow(velocity, rate, strip.station), air)
          .about_origin(strip.station - 20.0));
      }
      EXPECT_LT(total.moment[axis] * rate[axis], 0.0) <<
        regime.mach << " axis " << axis;
    }
  }
}

/// Taylor and Maccoll's equation, integrated here from the shock to the wall.
/// The formula of (18) has to follow it within what the note states.
TEST(AerodynamicsTests, ConePressureFollowsExactConicalFlow)
{
  const double gamma {1.4};
  const double half {0.5 * (gamma - 1.0)};
  int compared {0};
  for (const double mach : {1.5, 2.0, 3.0, 5.0})
  {
    for (double shock {std::asin(1.0 / mach) + 0.005}; shock < 0.9;
      shock += 0.02)
    {
      const double normal {mach * std::sin(shock)};
      const double turn {std::atan(2.0 / std::tan(shock) *
        (normal * normal - 1.0) /
        (mach * mach * (gamma + std::cos(2.0 * shock)) + 2.0))};
      const double normal_behind {std::sqrt((1.0 + half * normal * normal) /
        (gamma * normal * normal - half))};
      const double behind {normal_behind / std::sin(shock - turn)};
      const double speed {
        1.0 / std::sqrt(1.0 + 1.0 / (half * behind * behind))};
      // (V_r, V_r') in units of the largest speed, over the polar angle.
      using State = std::array<double, 2>;
      State state {
        speed * std::cos(shock - turn),
        -speed * std::sin(shock - turn)};
      const auto derivative = [&](const double angle, const State& y)
      {
        const double sound {half * (1.0 - y[0] * y[0] - y[1] * y[1])};
        return State {
          y[1],
          (y[0] * y[1] * y[1] -
            sound * (2.0 * y[0] + y[1] / std::tan(angle))) /
            (sound - y[1] * y[1])};
      };
      double angle {shock};
      const double step {-1.0e-4};
      while (state[1] < 0.0 && angle > 0.02)
      {
        const State here {derivative(angle, state)};
        // The last step ends on the wall, where V_r' = 0.
        const double left {-state[1] / here[1]};
        const double h {left < 0.0 && left > step ? left : step};
        const State k2 {derivative(angle + 0.5 * h, State {
          state[0] + 0.5 * h * here[0], state[1] + 0.5 * h * here[1]})};
        state[0] += h * k2[0];
        state[1] += h * k2[1];
        angle += h;
        if (h != step)
        {
          break;
        }
      }
      const double degrees {angle * 180.0 / pi};
      if (degrees < 5.0 || degrees > 20.0)
      {
        continue;
      }
      const double wall {state[0]};
      const double wall_mach_squared {
        wall * wall / (half * (1.0 - wall * wall))};
      const double pressure {
        (1.0 + gamma / (gamma + 1.0) * 2.0 * (normal * normal - 1.0)) *
        std::pow((1.0 + half * behind * behind) /
          (1.0 + half * wall_mach_squared), gamma / (gamma - 1.0))};
      const double exact {(pressure - 1.0) / (0.5 * gamma * mach * mach)};
      const double formula {windward_slope_pressure_coefficient(
        mach, std::sin(angle), gamma)};
      EXPECT_GT(formula / exact, 0.935) << mach << " " << degrees;
      EXPECT_LT(formula / exact, 1.035) << mach << " " << degrees;
      ++compared;
    }
  }
  EXPECT_GT(compared, 30);
}

/// What (18) does outside the range of the formula: held at Mach 1.5 below it,
/// fading out to Mach 0.8, and never above the stagnation pressure.
TEST(AerodynamicsTests, ConePressureIsHeldWhereTheFormulaFails)
{
  const double sine {std::sin(0.2)};
  const double held {windward_slope_pressure_coefficient(1.5, sine, 1.4)};
  EXPECT_DOUBLE_EQ(windward_slope_pressure_coefficient(1.3, sine, 1.4), held);
  EXPECT_NEAR(
    windward_slope_pressure_coefficient(1.0, sine, 1.4), 0.5 * held, 1.0e-15);
  EXPECT_EQ(windward_slope_pressure_coefficient(0.8, sine, 1.4), 0.0);
  EXPECT_LT(windward_slope_pressure_coefficient(1.6, sine, 1.4), held);
  // A wall across the stream, s = 1: 2 (1 + ...) is more than C_s.
  EXPECT_DOUBLE_EQ(windward_slope_pressure_coefficient(3.0, 1.0, 1.4),
    stagnation_pressure_coefficient(3.0, 1.4));
}

/// The flat-faced cylinder of NASA TM X-1658, Fig. 3, and of NACA RM L57F25:
/// the axial force stays as it is up to about 30 degrees, and is 0.75 and 0.90
/// of the stagnation pressure below and above the speed of sound.
TEST(AerodynamicsTests, ABluntFaceKeepsItsLoadToThirtyDegrees)
{
  const auto face = [](const double mach, const double degrees)
  {
    return leading_face_pressure_coefficient(
      mach, std::cos(degrees * pi / 180.0), 1.4) /
      stagnation_pressure_coefficient(mach, 1.4);
  };
  for (const double degrees : {0.0, 15.0, 29.0})
  {
    EXPECT_NEAR(face(0.6, degrees), 0.75, 1.0e-15);
    EXPECT_NEAR(face(2.86, degrees), 0.90, 1.0e-15);
  }
  EXPECT_NEAR(face(1.2, 0.0), 0.825, 1.0e-15);
  EXPECT_NEAR(face(2.86, 60.0), 0.90 * 1.15 * 0.5, 1.0e-15);
  EXPECT_NEAR(face(2.86, 90.0), 0.0, 1.0e-15);
}

/// Uniform pressure on a cone pushes on its base area, however the cone is cut:
/// F_x = -q C_p pi r_b^2, once the friction is taken off.
TEST(AerodynamicsTests, AConeHasThePressureOfItsSlope)
{
  const Body body {Body::create(3.0, 30.0, without_separation())};
  const Surroundings air {air_with_mean_free_path(1.0e-7)};
  for (const double mach : {1.6, 2.5})
  {
    const double speed {mach * air.atmosphere.speed_of_sound};
    const Vector velocity {{speed, 0.0, 0.0}};
    const std::array<double, 4> stations {20.0, 23.0, 27.0, 30.0};
    const std::array<double, 4> radii {1.5, 1.05, 0.45, 0.0};
    double drag {0.0};
    for (const Strip& strip : strips_along_profile<double>(stations, radii))
    {
      const LocalFlow<double> flow {LocalFlow<double>::uniform(velocity)};
      drag -= body.strip_load(strip, flow, air).force[0] -
        body.strip_load(Strip::create(0.0, strip.length, strip.radius, 0.0),
          flow, air).force[0];
    }
    const double coefficient {windward_slope_pressure_coefficient(
      mach, 0.15 / std::hypot(1.0, 0.15), 1.4)};
    EXPECT_NEAR(drag / (0.5 * air.atmosphere.density * speed * speed),
      coefficient * pi * 2.25, 1.0e-12) << mach;
  }
}

/// Broadside there is no axial stream: what is left along the axis is the
/// pressure of the crossflow on the slope, q_W P r r' L with P at the Mach
/// number of the whole stream. Straight ahead a cylinder has friction alone,
/// on its whole wall, with the Reynolds number of the whole length.
TEST(AerodynamicsTests, AxialForceHasTheRightStreamInEachTerm)
{
  const Body body {starship_like_body()};
  const Surroundings air {air_with_mean_free_path(1.0e-7)};
  const double speed {0.9 * air.atmosphere.speed_of_sound};
  const double pressure {0.5 * air.atmosphere.density * speed * speed};
  const double expected {pressure * -4.9 * 2.0 * 0.3 * 1.5};
  EXPECT_NEAR(body.strip_load(Strip::create(0.0, 1.5, 2.0, 0.3),
    LocalFlow<double>::uniform(Vector {{0.0, speed, 0.0}}), air).force[0],
    expected, 1.0e-12 * std::abs(expected));

  const double friction {pressure * 2.0 * pi * 2.0 * 1.5 *
    skin_friction_coefficient(0.9,
      air.atmosphere.density * speed * 50.0 / air.atmosphere.dynamic_viscosity,
      400.0 / 220.0, 220.0)};
  EXPECT_NEAR(body.strip_load(Strip::create(0.0, 1.5, 2.0, 0.0),
    LocalFlow<double>::uniform(Vector {{speed, 0.0, 0.0}}), air).force[0],
    -friction, 1.0e-12 * friction);
}

/// Blasius' equation f''' + f f'' / 2 = 0 from the wall outward with f'' = 1.
/// Its solutions scale, so the slope of the one that reaches f' = 1 is
/// f'(infinity)^(-3/2), and the mean friction is four times that over sqrt(Re).
TEST(AerodynamicsTests, LaminarFrictionSolvesBlasiusEquation)
{
  std::array<double, 3> y {0.0, 0.0, 1.0};
  const auto derivative = [](const double, const std::array<double, 3>& f)
  {
    return std::array<double, 3> {f[1], f[2], -0.5 * f[0] * f[2]};
  };
  const double h {0.005};
  for (int i {0}; i < 3000; ++i)
  {
    const auto shifted = [&](const std::array<double, 3>& k, const double s)
    {
      return std::array<double, 3> {
        y[0] + s * k[0], y[1] + s * k[1], y[2] + s * k[2]};
    };
    const auto k1 = derivative(0.0, y);
    const auto k2 = derivative(0.0, shifted(k1, 0.5 * h));
    const auto k3 = derivative(0.0, shifted(k2, 0.5 * h));
    const auto k4 = derivative(0.0, shifted(k3, h));
    for (std::size_t j {0}; j < 3; ++j)
    {
      y[j] += h / 6.0 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
    }
  }
  const double factor {4.0 / std::pow(y[1], 1.5)};
  EXPECT_NEAR(factor, laminar_friction_factor, 1.0e-6);
  // Without compressibility and heat transfer the law is Blasius' alone.
  EXPECT_NEAR(skin_friction_coefficient(0.0, 900.0, 1.0, 250.0),
    factor / 30.0, 1.0e-7);
  // At a Reynolds number of 1e7 it is Prandtl and Schlichting's 0.46 / 7^2.6.
  EXPECT_NEAR(skin_friction_coefficient(0.0, 1.0e7, 1.0, 250.0),
    0.46 / std::pow(7.0, 2.6), 1.0e-15);
}

/// The same flow is described by the gas at the reference temperature: drag per
/// area tau = C_F rho V^2 / 2 has to equal that of an incompressible gas of
/// density rho T / T* and viscosity mu*.
TEST(AerodynamicsTests, FrictionIsThatOfTheGasAtTheReferenceTemperature)
{
  const double temperature {216.65};
  const double mach {3.0};
  const double wall {1.9};
  const double reference {1.0 + 0.035 * 9.0 + 0.45 * 0.9};
  const auto sutherland = [](const double t)
  {
    return t * std::sqrt(t) / (t + 120.0);
  };
  const double reynolds {4.0e7};
  const double reference_reynolds {reynolds / reference *
    sutherland(temperature) / sutherland(reference * temperature)};
  EXPECT_NEAR(
    skin_friction_coefficient(mach, reynolds, wall, temperature),
    skin_friction_coefficient(0.0, reference_reynolds, 1.0, temperature) /
      reference,
    1.0e-15);
}

/// Broadside, a strip has the drag of a cylinder of finite length: the values
/// that the note quotes for a falling vehicle, 0.33 above the drag crisis.
TEST(AerodynamicsTests, BroadsideDragIsThatOfAFiniteCylinder)
{
  const Body body {Body::create(
    9.0, 45.0, AerodynamicCoefficients<double>::published())};
  const Strip strip {Strip::create(20.0, 2.0, 4.5, 0.0)};
  Surroundings air {air_with_mean_free_path(6.6e-8)};
  const double sound {air.atmosphere.speed_of_sound};
  const auto coefficient = [&](const double mach, const double reynolds)
  {
    const double speed {mach * sound};
    air.atmosphere.dynamic_viscosity =
      air.atmosphere.density * speed * 9.0 / reynolds;
    const Load load {body.strip_load(strip,
      LocalFlow<double>::uniform(Vector {{0.0, 0.0, speed}}), air)};
    EXPECT_EQ(load.force[0], 0.0);
    EXPECT_EQ(load.force[1], 0.0);
    expect_close(load.moment, Vector {{0.0, 0.0, 0.0}}, 0.0);
    return -load.force[2] /
      (0.5 * air.atmosphere.density * speed * speed * 18.0);
  };
  // eta = 1 - (1 - 0.62) h(M)
  EXPECT_NEAR(coefficient(0.2, 4.0e5), (1.0 - 0.38 * 0.95) * 1.20, 1.0e-12);
  EXPECT_NEAR(coefficient(0.2, 4.0e7), (1.0 - 0.38 * 0.95) * 0.53, 1.0e-12);
  EXPECT_NEAR(coefficient(0.01, 4.0e7), 0.33, 0.002);
  EXPECT_NEAR(coefficient(0.8, 4.0e5), 1.51, 1.0e-12);
  EXPECT_NEAR(coefficient(2.0, 1.0e8), 1.41, 1.0e-12);
  // From Mach 5 on, two thirds of the stagnation pressure.
  EXPECT_NEAR(coefficient(7.0, 1.0e8),
    2.0 / 3.0 * stagnation_pressure_coefficient(7.0, 1.4), 1.0e-12);
}

/// (23): slender-body flow to Mach 3, Newton's from Mach 5, and half of each at
/// Mach 4, for the lateral force of a sloping strip.
TEST(AerodynamicsTests, NewtonTakesOverBetweenMachThreeAndFive)
{
  const Body body {starship_like_body()};
  const Surroundings air {air_with_mean_free_path(1.0e-7)};
  const AtmosphereState<double>& a {air.atmosphere};
  const Strip strip {Strip::create(0.0, 2.0, 3.0, -0.3)};
  for (const auto& [mach, share] : {
    std::pair {2.9, 0.0}, std::pair {4.0, 0.5}, std::pair {6.0, 1.0}})
  {
    const double speed {mach * a.speed_of_sound};
    const Vector velocity {{0.8 * speed, -0.36 * speed, 0.48 * speed}};
    const LocalFlow<double> flow {LocalFlow<double>::uniform(velocity)};
    // The ends cost nothing from a crossflow Mach number of 0.8 on.
    const double drag {body.coefficients().crossflow_drag(0.6 * mach, 1.0e8)};
    const Vector slender {add(
      potential_strip_force(
        strip, flow, a.density, ward_factor(velocity[0], speed)),
      crossflow_strip_force(strip, velocity, a.density, drag))};
    const Vector newton {newtonian_strip_force(strip, velocity, a.density,
      stagnation_pressure_coefficient(mach, 1.4))};
    const Vector force {body.strip_load(strip, flow, air).force};
    for (const int i : {1, 2})
    {
      const double expected {(1.0 - share) * slender[i] + share * newton[i]};
      EXPECT_NEAR(force[i], expected, 1.0e-12 * std::abs(expected)) << mach;
    }
  }
}

//------------------------------------------------------------------------------
// Free-molecular flow
//------------------------------------------------------------------------------

/// Test particles against (26) and (27). Molecules of a drifting Maxwellian are
/// drawn for points all over the wall of a strip. Each brings its momentum and
/// leaves with the mean momentum of a Maxwellian at the wall temperature.
TEST(AerodynamicsTests, FreeMolecularStripAgreesWithTestParticles)
{
  struct Case
  {
    double slope;
    Vector speed_ratio;
  };
  std::mt19937_64 engine {20261226};
  // Units of sqrt(2 R T): each component has the variance 1/2.
  std::normal_distribution<double> thermal {0.0, std::sqrt(0.5)};
  const double wall_ratio {0.45};
  for (const Case& c : {
    Case {-0.7, Vector {{1.6, -0.6, 0.9}}},
    Case {0.9, Vector {{0.8, 0.5, 1.1}}},
    Case {-0.25, Vector {{-1.2, 0.0, 2.0}}}})
  {
    const Strip strip {Strip::create(5.0, 1.5, 1.0, c.slope)};
    const MolecularStream<double> stream {
      c.speed_ratio, 1.0, std::sqrt(wall_ratio)};
    constexpr int count {2000000};
    Load sum {Load::zero()};
    const double slant {std::sqrt(strip.slant_squared())};
    for (int i {0}; i < count; ++i)
    {
      // Places of the additive recurrence of the plastic number: more even than
      // random ones.
      const double s {std::fmod(0.7548776662466927 * i, 1.0) - 0.5};
      const double phi {2.0 * pi * std::fmod(0.5698402909980532 * i, 1.0)};
      const double xi {s * strip.length};
      const double r {strip.radius + strip.radius_slope * xi};
      const Vector normal {{
        -c.slope / slant, std::cos(phi) / slant, std::sin(phi) / slant}};
      const Vector molecule {{
        thermal(engine) - c.speed_ratio[0],
        thermal(engine) - c.speed_ratio[1],
        thermal(engine) - c.speed_ratio[2]}};
      const double arriving {std::max(-dot(molecule, normal), 0.0)};
      // rho (2 R T) = 2 p. The mean normal speed of leaving molecules is
      // sqrt(pi R T_w / 2). The ambient pressure is taken off.
      const double recoil {arriving * std::sqrt(pi * wall_ratio) / 2.0};
      const Vector traction {add_scaled(
        scale(molecule, 2.0 * arriving), 1.0 - 2.0 * recoil, normal)};
      const Vector force {
        scale(traction, 2.0 * pi * r * slant * strip.length / count)};
      const Vector arm {{xi, r * std::cos(phi), r * std::sin(phi)}};
      sum = sum.add(Load {force, cross(arm, force)});
    }
    const Load load {stream.strip_load(strip)};
    // Standard error of the mean: below 2e-3 of the load.
    expect_close(load.force, sum.force, 6.0e-3 * norm(sum.force));
    expect_close(load.moment, sum.moment, 6.0e-3 * norm(sum.force));
    EXPECT_GT(norm(load.moment), 0.1 * norm(load.force));
  }
}

/// Speed ratio from pressure and density alone, S^2 = V^2 / (2 p / rho); and a
/// thin plate, (34), is a wall with a front and a back, (25).
TEST(AerodynamicsTests, AThinPlateIsAWallWithTwoSides)
{
  const Surroundings air {air_with_mean_free_path(50.0)};
  Draws draws {31};
  for (int i {0}; i < 100; ++i)
  {
    const Vector velocity {
      scale(draws.direction(), draws.between(0.0, 9000.0))};
    const auto stream = MolecularStream<double>::create(velocity, air);
    const double ratio {dot(velocity, velocity) * air.atmosphere.density /
      (2.0 * air.atmosphere.pressure)};
    EXPECT_NEAR(dot(stream.speed_ratio, stream.speed_ratio), ratio,
      1.0e-13 * ratio);
    EXPECT_NEAR(stream.wall_root * stream.wall_root, 400.0 / 220.0, 1.0e-14);
    const Vector normal {draws.direction()};
    const Vector sides {
      add(stream.traction(normal), stream.traction(scale(normal, -1.0)))};
    // Each side alone has the momentum of the gas at rest, p, to cancel.
    expect_close(stream.plate_traction(normal), sides,
      4.0e-14 * air.atmosphere.pressure * (1.0 + ratio));
  }
}

/// The constants of (28) one at a time, with x = limit - log10(Kn): the weight
/// is 1 at x = 0, exp(-factor) at x = 1, and at x = 2 the logarithm is larger
/// by 2^exponent.
TEST(AerodynamicsTests, TheBridgeHasTheConstantsOfItsSource)
{
  const auto normal = [](const double x)
  {
    return bridging_weights(std::pow(10.0, 1.3849 - x)).normal;
  };
  const auto axial = [](const double x)
  {
    return bridging_weights(std::pow(10.0, 1.2042 - x)).axial;
  };
  EXPECT_EQ(normal(-1.0e-6), 1.0);
  EXPECT_EQ(axial(-1.0e-6), 1.0);
  EXPECT_LT(normal(1.0e-3), 1.0);
  EXPECT_LT(axial(1.0e-3), 1.0);
  EXPECT_NEAR(-std::log(normal(1.0)), 0.2998, 1.0e-13);
  EXPECT_NEAR(-std::log(axial(1.0)), 0.2262, 1.0e-13);
  EXPECT_NEAR(std::log2(std::log(normal(2.0)) / std::log(normal(1.0))),
    1.7128, 1.0e-12);
  EXPECT_NEAR(std::log2(std::log(axial(2.0)) / std::log(axial(1.0))),
    1.8410, 1.0e-12);
}

/// The two sides of a plate at rest, colder than the gas, are pushed alike; a
/// closed body at rest feels nothing at all.
TEST(AerodynamicsTests, ColdWallsAtRestDoNotMoveAClosedBody)
{
  const Body body {starship_like_body()};
  Surroundings air {air_with_mean_free_path(5.0e3)};
  air.wall_temperature = 90.0;
  const Vector still {{0.0, 0.0, 0.0}};
  const std::array<double, 4> stations {0.0, 20.0, 40.0, 50.0};
  const std::array<double, 4> radii {4.0, 4.5, 3.0, 1.0};
  Vector total {{0.0, 0.0, 0.0}};
  double largest {0.0};
  for (const Strip& strip : strips_along_profile<double>(stations, radii))
  {
    const Load load {
      body.strip_load(strip, LocalFlow<double>::uniform(still), air)};
    total = add(total, load.force);
    largest = std::max(largest, norm(load.force));
  }
  for (const auto& face : {
    EndFace<double>::create(0.0, 4.0, Facing::Aft),
    EndFace<double>::create(50.0, 1.0, Facing::Forward)})
  {
    total = add(total, body.end_face_load(
      face, still, EngineExhaust<double>::none(), air).force);
  }
  EXPECT_GT(largest, 0.0);
  EXPECT_LT(norm(total), 1.0e-13 * largest);
}

/// Halving the interval of the trapezoidal rule, on a stream at orbital speed:
/// the error the note gives for 24 intervals, 2.3e-3 of rho V^2 r L / 2.
TEST(AerodynamicsTests, TwentyFourIntervalsResolveTheShadow)
{
  Draws draws {7};
  for (int i {0}; i < 60; ++i)
  {
    const double speed {draws.between(1.0, 35.0)};
    const Strip strip {
      Strip::create(0.0, 1.0, 1.0, draws.between(-1.8, 1.8))};
    const MolecularStream<double> stream {
      scale(draws.direction(), speed), 1.0, 1.2};
    // The same integral with 4000 midpoints.
    constexpr int fine {4000};
    const double slant {std::sqrt(strip.slant_squared())};
    Vector force {{0.0, 0.0, 0.0}};
    for (int k {0}; k < fine; ++k)
    {
      const double phi {2.0 * pi * (k + 0.5) / fine};
      force = add_scaled(force, 2.0 * pi * slant / fine,
        stream.traction(Vector {{
          -strip.radius_slope / slant,
          std::cos(phi) / slant,
          std::sin(phi) / slant}}));
    }
    // rho V^2 / 2 = S^2 p
    expect_close(stream.strip_load(strip).force, force,
      2.3e-3 * speed * speed);
  }
}

TEST(AerodynamicsTests, TheBridgeIsAConvexMixture)
{
  const Body body {starship_like_body()};
  const Strip strip {Strip::create(30.0, 4.0, 4.0, -0.2)};
  double previous {-1.0};
  for (int i {0}; i <= 90; ++i)
  {
    const Surroundings air {
      air_with_mean_free_path(9.0 * std::pow(10.0, -6.0 + 0.1 * i))};
    const BridgingWeights<double> share {body.bridging(air)};
    EXPECT_GE(share.normal, previous);
    previous = share.normal;
    EXPECT_GE(share.axial, 0.0);
    EXPECT_LE(share.axial, 1.0);
    const Vector velocity {{6000.0, 0.0, 3000.0}};
    const LocalFlow<double> flow {LocalFlow<double>::uniform(velocity)};
    const Load load {body.strip_load(strip, flow, air)};
    const Load dense {body.continuum_strip_load(strip, flow, air)};
    const Load thin {
      MolecularStream<double>::create(velocity, air).strip_load(strip)};
    for (const int axis : {0, 2})
    {
      const double low {std::min(dense.force[axis], thin.force[axis])};
      const double high {std::max(dense.force[axis], thin.force[axis])};
      const double slack {1.0e-12 * (high - low)};
      EXPECT_GE(load.force[axis], low - slack);
      EXPECT_LE(load.force[axis], high + slack);
    }
    if (share.normal == 1.0 && share.axial == 1.0)
    {
      expect_close(load.force, thin.force, 0.0);
      expect_close(load.moment, thin.moment, 0.0);
    }
    if (i < 10)
    {
      expect_close(load.force, dense.force, 0.0);
    }
  }
  EXPECT_EQ(previous, 1.0);
}

/// (29) term by term, half way into rarefied flow, Kn on the diameter: B_A
/// belongs to the force along the axis of a strip or a face and in the plane of
/// a flap, B_N to the rest. The dense part comes from the same air with a mean
/// free path of nothing, so that no other branch is asked twice.
TEST(AerodynamicsTests, EachForceHasItsShareOfTheBridge)
{
  const Body body {starship_like_body()};
  const Surroundings air {air_with_mean_free_path(9.0 * 0.3)};
  Surroundings dense {air};
  dense.atmosphere.mean_free_path = 0.0;
  const BridgingWeights<double> share {bridging_weights(0.3)};
  ASSERT_GT(share.axial - share.normal, 0.05);
  const Vector velocity {{5000.0, 1500.0, 4000.0}};
  const auto stream = MolecularStream<double>::create(velocity, air);
  const auto mix = [&](const Vector& a, const Vector& b, const Vector& result)
  {
    const double size {1.0e-12 * (norm(a) + norm(b))};
    EXPECT_NEAR(result[0],
      (1.0 - share.axial) * a[0] + share.axial * b[0], size);
    for (const int i : {1, 2})
    {
      EXPECT_NEAR(result[i],
        (1.0 - share.normal) * a[i] + share.normal * b[i], size);
    }
  };
  const Strip strip {Strip::create(0.0, 2.0, 3.0, -0.4)};
  const LocalFlow<double> flow {LocalFlow<double>::uniform(velocity)};
  mix(body.strip_load(strip, flow, dense).force, stream.strip_load(strip).force,
    body.strip_load(strip, flow, air).force);
  const auto face = EndFace<double>::create(0.0, 2.0, Facing::Forward);
  const auto none = EngineExhaust<double>::none();
  mix(body.end_face_load(face, velocity, none, dense).force,
    scale(stream.traction(Vector {{1.0, 0.0, 0.0}}), face.area()),
    body.end_face_load(face, velocity, none, air).force);

  // The flap lies in the plane of y and z, so that its normal is x.
  const auto flap = FlapSurface<double>::create(6.0, 2.0, 3.0, 1.0,
    Vector {{0.0, 0.0, 0.0}}, Vector {{0.0, 1.0, 0.0}},
    Vector {{0.0, 0.0, 1.0}});
  const Vector a {body.flap_load(flap, 0.0, velocity, dense).load.force};
  const Vector b {
    scale(stream.plate_traction(Vector {{1.0, 0.0, 0.0}}), 6.0)};
  const Vector both {body.flap_load(flap, 0.0, velocity, air).load.force};
  const double size {1.0e-12 * (norm(a) + norm(b))};
  EXPECT_NEAR(
    both[0], (1.0 - share.normal) * a[0] + share.normal * b[0], size);
  EXPECT_NEAR(both[1], share.axial * b[1], size);
  EXPECT_NEAR(both[2], share.axial * b[2], size);
}

//------------------------------------------------------------------------------
// Symmetry and similarity of every load
//------------------------------------------------------------------------------

/// A mirror in the plane x = 0 exchanges nose and tail. Forces are reflected as
/// polar vectors, moments and hinge axes as axial ones. No law may know which
/// end is which except through r', the outward normal and u.
TEST(AerodynamicsTests, TheMirrorImageHasTheMirroredLoad)
{
  const Body body {starship_like_body()};
  Draws draws {11};
  for (const Regime& regime : regimes)
  {
    const Surroundings air {air_with_mean_free_path(regime.mean_free_path)};
    const double speed {regime.mach * air.atmosphere.speed_of_sound};
    const double size {40.0 *
      (air.atmosphere.density * speed * speed + air.atmosphere.pressure)};
    for (int i {0}; i < 40; ++i)
    {
      const Vector velocity {scale(draws.direction(), speed)};
      const Vector rate {draws.direction()};
      const double slope {draws.between(-1.5, 1.5)};
      const Strip strip {Strip::create(17.0, 2.0, 2.0, slope)};
      const Strip image {Strip::create(-17.0, 2.0, 2.0, -slope)};
      const Load load {body.strip_load(strip,
        LocalFlow<double> {velocity, Vector {{0.0, rate[1], rate[2]}}}, air)};
      const Load mirrored {body.strip_load(image,
        LocalFlow<double> {
          reflected(velocity), Vector {{0.0, -rate[1], -rate[2]}}}, air)};
      expect_close(mirrored.force, reflected(load.force), 1.0e-14 * size);
      expect_close(
        mirrored.moment, reflected_axial(load.moment), 4.0e-14 * size);

      const EngineExhaust<double> exhaust {
        i % 2 == 0 ? 0.0 : draws.between(0.0, 3.0) * size, 3.0};
      const Load face {body.end_face_load(
        EndFace<double>::create(1.0, 2.0, Facing::Aft),
        velocity, exhaust, air)};
      const Load turned {body.end_face_load(
        EndFace<double>::create(-1.0, 2.0, Facing::Forward),
        reflected(velocity), exhaust, air)};
      expect_close(turned.force, reflected(face.force), 1.0e-14 * size);

      const Vector hinge {scale(draws.direction(), 5.0)};
      const Vector axis {draws.direction()};
      const Vector edge {cross(axis, draws.direction())};
      const double deflection {draws.between(-1.5, 1.5)};
      const FlapLoad<double> flap {body.flap_load(
        FlapSurface<double>::create(9.0, 2.0, 5.0, 1.1, hinge, axis, edge),
        deflection, velocity, air)};
      const FlapLoad<double> flap_image {body.flap_load(
        FlapSurface<double>::create(9.0, 2.0, 5.0, 1.1, reflected(hinge),
          reflected_axial(axis), reflected(edge)),
        deflection, reflected(velocity), air)};
      expect_close(
        flap_image.load.force, reflected(flap.load.force), 1.0e-14 * size);
      expect_close(flap_image.load.moment, reflected_axial(flap.load.moment),
        4.0e-14 * size);
      EXPECT_NEAR(flap_image.hinge_moment, flap.hinge_moment, 4.0e-14 * size);

      const Vector span {{0.0, axis[1], axis[2]}};
      const Vector fin {body.grid_fin_force(
        GridFin<double>::create(3.0, hinge, span), deflection, velocity, air)};
      const Vector fin_image {body.grid_fin_force(
        GridFin<double>::create(3.0, reflected(hinge), reflected_axial(span)),
        deflection, reflected(velocity), air)};
      expect_close(fin_image, reflected(fin), 1.0e-14 * size);
    }
  }
}

/// A flap knows no direction but its own axes and the velocity, so turning all
/// of them together turns the load, about any axis.
TEST(AerodynamicsTests, AFlapHasNoPreferredFrame)
{
  const Body body {starship_like_body()};
  Draws draws {13};
  for (const Regime& regime : regimes)
  {
    const Surroundings air {air_with_mean_free_path(regime.mean_free_path)};
    const double speed {regime.mach * air.atmosphere.speed_of_sound};
    const double size {40.0 *
      (air.atmosphere.density * speed * speed + air.atmosphere.pressure)};
    for (int i {0}; i < 20; ++i)
    {
      const auto turn = rotation_matrix(
        quaternion_from_axis_angle(draws.direction(), draws.between(0.0, 6.0)));
      const auto turned = [&](const Vector& a)
      {
        return matrix_vector_product(turn, a);
      };
      const Vector velocity {scale(draws.direction(), speed)};
      const Vector hinge {scale(draws.direction(), 4.0)};
      const Vector axis {draws.direction()};
      const Vector edge {cross(axis, draws.direction())};
      const double deflection {draws.between(-1.5, 1.5)};
      const FlapLoad<double> load {body.flap_load(
        FlapSurface<double>::create(9.0, 2.0, 5.0, 1.1, hinge, axis, edge),
        deflection, velocity, air)};
      const FlapLoad<double> rotated {body.flap_load(
        FlapSurface<double>::create(9.0, 2.0, 5.0, 1.1, turned(hinge),
          turned(axis), turned(edge)),
        deflection, turned(velocity), air)};
      expect_close(rotated.load.force, turned(load.load.force), 2.0e-14 * size);
      expect_close(
        rotated.load.moment, turned(load.load.moment), 8.0e-14 * size);
      EXPECT_NEAR(rotated.hinge_moment, load.hinge_moment, 8.0e-14 * size);
      // An actuator that turns the flap by d delta works against the air. The
      // moment about the hinge is the moment of the whole load about any point
      // of the hinge line.
      const Load moved {load.load.about(scale(axis, -3.0))};
      EXPECT_NEAR(dot(moved.moment, axis), load.hinge_moment, 8.0e-14 * size);
    }
  }
}

/// Similarity: a vehicle 7 times as large in air 7 times as thin has the same
/// Mach, Reynolds and Knudsen numbers and the same coefficients. Forces are
/// 7 times and moments 49 times as large. A quantity with a wrong unit, or a
/// length where the diameter belongs, breaks this.
TEST(AerodynamicsTests, SimilarVehiclesHaveSimilarLoads)
{
  const double k {7.0};
  const auto coefficients = AerodynamicCoefficients<double>::published();
  const Body small {Body::create(1.2, 9.0, coefficients)};
  const Body large {Body::create(1.2 * k, 9.0 * k, coefficients)};
  Draws draws {17};
  for (const Regime& regime : regimes)
  {
    const Surroundings dense {
      air_with_mean_free_path(regime.mean_free_path / 8.0)};
    Surroundings thin {dense};
    thin.atmosphere.density /= k;
    thin.atmosphere.pressure /= k;
    thin.atmosphere.mean_free_path *= k;
    const double speed {regime.mach * dense.atmosphere.speed_of_sound};
    for (int i {0}; i < 20; ++i)
    {
      const Vector velocity {scale(draws.direction(), speed)};
      const Vector rate {scale(draws.direction(), 0.01 * speed)};
      const double slope {draws.between(-1.0, 1.0)};
      const auto strip_load = [&](const Body& body, const double factor,
        const Surroundings& air)
      {
        return body.strip_load(
          Strip::create(0.0, 0.8 * factor, 0.5 * factor, slope),
          LocalFlow<double> {velocity, scale(rate, 1.0 / factor)}, air);
      };
      const Load a {strip_load(small, 1.0, dense)};
      const Load b {strip_load(large, k, thin)};
      expect_close(b.force, scale(a.force, k), 1.0e-12 * k * norm(a.force));
      expect_close(b.moment, scale(a.moment, k * k),
        1.0e-12 * k * k * norm(a.force));

      const double thrust {draws.between(0.0, 2.0) *
        dense.atmosphere.density * speed * speed};
      const auto face_load = [&](const Body& body, const double factor,
        const Surroundings& air)
      {
        return body.end_face_load(
          EndFace<double>::create(0.0, 0.6 * factor, Facing::Aft), velocity,
          EngineExhaust<double>::create(
            thrust * factor, 0.3 * factor * factor), air).force;
      };
      const Vector c {face_load(small, 1.0, dense)};
      expect_close(face_load(large, k, thin), scale(c, k), 1.0e-12 * k *
        norm(c));

      const auto flap_load = [&](const Body& body, const double factor,
        const Surroundings& air)
      {
        return body.flap_load(FlapSurface<double>::create(
          0.5 * factor * factor, 0.5 * factor, 1.2 * factor, 0.2 * factor,
          Vector {{0.0, 0.0, 0.0}}, Vector {{1.0, 0.0, 0.0}},
          Vector {{0.0, 1.0, 0.0}}), 0.4, velocity, air);
      };
      const FlapLoad<double> d {flap_load(small, 1.0, dense)};
      const FlapLoad<double> e {flap_load(large, k, thin)};
      const double size {norm(d.load.force)};
      expect_close(e.load.force, scale(d.load.force, k), 1.0e-12 * k * size);
      EXPECT_NEAR(e.hinge_moment, k * k * d.hinge_moment,
        1.0e-12 * k * k * size);
    }
  }
}

/// A whole closed body, engines off, in still air: the power of the load on the
/// moving body is never positive.
TEST(AerodynamicsTests, StillAirOnlyTakesEnergy)
{
  const Body body {starship_like_body()};
  Draws draws {19};
  for (const Regime& regime : regimes)
  {
    const Surroundings air {air_with_mean_free_path(regime.mean_free_path)};
    const double speed {regime.mach * air.atmosphere.speed_of_sound};
    for (int i {0}; i < 60; ++i)
    {
      const std::array<double, 5> stations {0.0, 4.0, 30.0, 42.0, 50.0};
      std::array<double, 5> radii {};
      for (double& radius : radii)
      {
        radius = draws.between(0.5, 4.5);
      }
      radii[4] = i % 2 == 0 ? 0.0 : radii[4];
      const Vector velocity {scale(draws.direction(), speed)};
      double power {0.0};
      for (const Strip& strip : strips_along_profile<double>(stations, radii))
      {
        power += dot(velocity, body.strip_load(
          strip, LocalFlow<double>::uniform(velocity), air).force);
      }
      power += dot(velocity, body.end_face_load(
        EndFace<double>::create(0.0, radii[0], Facing::Aft), velocity,
        EngineExhaust<double>::none(), air).force);
      if (radii[4] > 0.0)
      {
        power += dot(velocity, body.end_face_load(
          EndFace<double>::create(50.0, radii[4], Facing::Forward), velocity,
          EngineExhaust<double>::none(), air).force);
      }
      EXPECT_LT(power, 0.0) << regime.mach << " " << regime.mean_free_path;
    }
  }
}

//------------------------------------------------------------------------------
// Ends, flaps and grid fins
//------------------------------------------------------------------------------

/// The laws of (20) to (22) at their knots, in the units of the note.
TEST(AerodynamicsTests, EnginesChangeTheEndTheyStandOn)
{
  const Body body {starship_like_body()};
  const Surroundings air {air_with_mean_free_path(1.0e-7)};
  const auto base = EndFace<double>::create(0.0, 4.5, Facing::Aft);
  const double area {base.area()};
  const auto axial = [&](const double mach, const double thrust_coefficient,
    const double exit_share)
  {
    const double speed {mach * air.atmosphere.speed_of_sound};
    const double pressure {0.5 * air.atmosphere.density * speed * speed};
    const EngineExhaust<double> exhaust {
      EngineExhaust<double>::create(
        thrust_coefficient * pressure * area, exit_share * area)};
    return body.end_face_load(
      base, Vector {{speed, 0.0, 0.0}}, exhaust, air).force[0] /
      (pressure * area);
  };
  // Suction pulls the base backward: 0.156 below Mach 0.9, 0.224 at 1.25.
  EXPECT_NEAR(axial(0.8, 0.0, 0.0), -0.156, 1.0e-13);
  EXPECT_NEAR(axial(1.25, 0.0, 0.0), -0.224, 1.0e-13);
  // At Mach 8 the vacuum, 2 / (1.4 * 64) = 0.02232, is below the table's last
  // value 0.022 by a little; at Mach 12 it is the bound.
  EXPECT_NEAR(axial(8.0, 0.0, 0.0), -0.022, 1.0e-13);
  EXPECT_NEAR(axial(12.0, 0.0, 0.0), -2.0 / (1.4 * 144.0), 1.0e-13);
  // Half the switch at C_T = 1/2, all of it from 1 on.
  EXPECT_NEAR(axial(1.25, 0.5, 0.4),
    -0.224 * (0.5 + 0.5 * 0.82 * 0.6), 1.0e-13);
  EXPECT_NEAR(axial(1.25, 30.0, 0.4), -0.224 * 0.82 * 0.6, 1.0e-13);
  EXPECT_NEAR(axial(1.25, 30.0, 1.05), 0.0, 1.0e-15);
  // Backward flight at Mach 2: 0.9 C_s on the face, 0.08 of it at C_T = 2.
  const double stagnation {stagnation_pressure_coefficient(2.0, 1.4)};
  EXPECT_NEAR(axial(-2.0, 0.0, 0.0), 0.9 * stagnation, 1.0e-12);
  EXPECT_NEAR(axial(-2.0, 2.0, 0.4), 0.9 * 0.08 * stagnation, 1.0e-12);
  EXPECT_EQ(axial(-2.0, 20.0, 0.4), 0.0);
  // Newtonian from Mach 5: the whole stagnation pressure.
  EXPECT_NEAR(axial(-6.0, 0.0, 0.0),
    stagnation_pressure_coefficient(6.0, 1.4), 1.0e-12);
  // With engines burning at rest, C_T is infinite and nothing is felt.
  const Load rest {body.end_face_load(base, Vector {{0.0, 0.0, 0.0}},
    EngineExhaust<double>::create(1.0e7, 5.0), air)};
  expect_close(rest.force, Vector {{0.0, 0.0, 0.0}}, 0.0);
}

/// A flat face can feel a pressure only along its normal. The lateral force of
/// (14) is that of the air it turns onto the wall behind it, and is gone at
/// Mach 5, half of it at Mach 4.
TEST(AerodynamicsTests, AFlatFaceIsNotPushedSidewaysByAThinShockLayer)
{
  const Body body {starship_like_body()};
  const Surroundings air {air_with_mean_free_path(1.0e-7)};
  const auto face = EndFace<double>::create(50.0, 2.0, Facing::Forward);
  for (const auto& [mach, share] : {
    std::pair {2.0, 1.0}, std::pair {4.0, 0.5}, std::pair {5.0, 0.0},
    std::pair {9.0, 0.0}})
  {
    const double speed {mach * air.atmosphere.speed_of_sound};
    const Vector velocity {{0.8 * speed, 0.0, 0.6 * speed}};
    // rho u kappa S W with kappa = cos(alpha / 2) = sqrt(0.9).
    const double full {-air.atmosphere.density * 0.48 * speed * speed *
      std::sqrt(0.9) * face.area()};
    EXPECT_NEAR(body.end_face_load(
      face, velocity, EngineExhaust<double>::none(), air).force[2],
      share * full, -1.0e-12 * full) << mach;
  }
}

/// Kirchhoff's flow past a plate: chord, force and moment integrated from the
/// pressure in the variable t of the note, section 8, against the load that
/// flap_load returns for a slow flap. The free edge leads.
TEST(AerodynamicsTests, SlowPlatesFollowTheFreeStreamline)
{
  const Body body {starship_like_body()};
  const Surroundings air {air_with_mean_free_path(6.6e-8)};
  const double speed {1.0e-3 * air.atmosphere.speed_of_sound};
  const auto flap = FlapSurface<double>::create(
    6.0, 2.0, 3.0, 1.0, Vector {{0.0, 0.0, 0.0}}, Vector {{0.0, 1.0, 0.0}},
    Vector {{1.0, 0.0, 0.0}});
  for (const double alpha : {0.2, 0.7, 1.2, 0.5 * pi})
  {
    // t = -cos(phi) takes the root out of the integrands.
    double chord {0.0};
    double force {0.0};
    double moment {0.0};
    constexpr int steps {20000};
    for (int i {0}; i < steps; ++i)
    {
      const double phi {pi * (i + 0.5) / steps};
      const double t {-std::cos(phi)};
      const double r {std::sin(phi)};
      const double dt {r * pi / steps};
      const double slope {
        2.0 * (1.0 + r) / std::pow(1.0 - t * std::cos(alpha), 3) * dt};
      const double load {2.0 * r / (1.0 + r) * slope};
      force += load;
      moment += load * (chord + 0.5 * slope);
      chord += slope;
    }
    // Along the plate the air runs to +t, so t = -1 is the edge that leads.
    const double place {moment / force / chord};
    const double coefficient {force / chord};
    // The velocity leads with the free edge, which lies along +x.
    const Vector velocity {{speed * std::cos(alpha), 0.0,
      speed * std::sin(alpha)}};
    const FlapLoad<double> load {body.flap_load(flap, 0.0, velocity, air)};
    const double pressure {0.5 * air.atmosphere.density * speed * speed * 6.0};
    // 1.14 C_s at 90 degrees, where Kirchhoff has 2 pi / (4 + pi).
    EXPECT_NEAR(norm(load.load.force) / pressure,
      1.14 * coefficient * (4.0 + pi) / (2.0 * pi), 2.0e-5) << alpha;
    EXPECT_LT(load.load.force[2], 0.0);
    const double distance {load.load.moment[1] / -load.load.force[2]};
    EXPECT_NEAR(distance, 2.0 - 2.0 * place, 2.0e-5) << alpha;
  }
}

/// The limits of (32): Ackeret's slope 4 / sqrt(M^2 - 1) for a fast plate at a
/// small angle, Newton's C_s sin^2 at any other, and never more than stagnation
/// pressure in front of a vacuum.
TEST(AerodynamicsTests, FastPlatesFollowLinearTheoryAndNewton)
{
  for (const double gamma : {1.29, 1.4})
  {
    const double stagnation {stagnation_pressure_coefficient(1.0e5, gamma)};
    // kappa_p holds C_s of air, so the slope is 4 / M in air and 2 % more in
    // carbon dioxide, whose C_s is as much larger.
    const double mach {1000.0};
    const double sine {1.0e-9};
    const double slope {
      plate_normal_force_coefficient(mach, sine, 1.0, gamma) / sine};
    EXPECT_NEAR(slope * std::sqrt(mach * mach - 1.0),
      4.0 * stagnation / stagnation_pressure_coefficient(1.0e5, 1.4),
      1.0e-4) << gamma;
    for (const double sine : {0.1, 0.5, 1.0})
    {
      EXPECT_NEAR(plate_normal_force_coefficient(1.0e5, sine, 1.0, gamma),
        stagnation * sine * sine, 1.0e-4) << gamma << " " << sine;
    }
    EXPECT_DOUBLE_EQ(plate_normal_force_coefficient(2.0, 1.0, 1.9, gamma),
      stagnation_pressure_coefficient(2.0, gamma) + 2.0 / (gamma * 4.0));
  }
}

/// A rectangle does not know on which edge it is hinged. The same plate with
/// chord and span exchanged, hinged on the edge next to the first, has the same
/// load about the same point.
TEST(AerodynamicsTests, ChordAndSpanAreTheSameToTheAir)
{
  const Body body {starship_like_body()};
  Draws draws {37};
  for (const Regime& regime : regimes)
  {
    const Surroundings air {air_with_mean_free_path(regime.mean_free_path)};
    const double speed {regime.mach * air.atmosphere.speed_of_sound};
    const double size {40.0 *
      (air.atmosphere.density * speed * speed + air.atmosphere.pressure)};
    for (int i {0}; i < 20; ++i)
    {
      const Vector velocity {scale(draws.direction(), speed)};
      const Vector hinge {scale(draws.direction(), 3.0)};
      const Vector axis {draws.direction()};
      const Vector raw {cross(axis, draws.direction())};
      const Vector edge {scale(raw, 1.0 / norm(raw))};
      // Centroid 1 from the first hinge and 2.5 from the second.
      const Vector next {
        add_scaled(add_scaled(hinge, 1.0, edge), 2.5, axis)};
      const Load one {body.flap_load(FlapSurface<double>::create(
        10.0, 2.0, 5.0, 1.0, hinge, axis, edge), 0.0, velocity, air).load};
      const Load other {body.flap_load(FlapSurface<double>::create(
        10.0, 5.0, 2.0, 2.5, next, edge, scale(axis, -1.0)),
        0.0, velocity, air).load};
      expect_close(one.force, other.force, 2.0e-14 * size);
      expect_close(one.about(hinge).moment, other.about(next).moment,
        1.0e-13 * size);
    }
  }
}

/// A fin turned by delta in axial flow is a fin at rest in a stream that comes
/// from -delta, seen in its own axes. The power it takes is half rho A |V_g|
/// (C_N V_k^2 + C_A V_g^2).
TEST(AerodynamicsTests, GridFinsTakeTheEnergyOfTheFlowTheyTurn)
{
  const Body body {starship_like_body()};
  const Surroundings air {air_with_mean_free_path(1.0e-7)};
  const double sound {air.atmosphere.speed_of_sound};
  Draws draws {23};
  for (int i {0}; i < 200; ++i)
  {
    const double mach {draws.between(0.1, 4.0)};
    const Vector velocity {scale(draws.direction(), mach * sound)};
    const double deflection {draws.between(-1.5, 1.5)};
    const double angle {draws.between(0.0, 2.0 * pi)};
    const Vector span {{0.0, std::cos(angle), std::sin(angle)}};
    const auto fin = GridFin<double>::create(
      5.0, Vector {{60.0, 0.0, 0.0}}, scale(span, 3.0));
    const Vector force {body.grid_fin_force(fin, deflection, velocity, air)};
    const auto turn = rotation_matrix(
      quaternion_from_axis_angle(span, deflection));
    const Vector cells {
      matrix_vector_product(turn, Vector {{1.0, 0.0, 0.0}})};
    const double through {dot(velocity, cells)};
    const double along {dot(velocity, span)};
    const double across_squared {
      mach * mach * sound * sound - through * through - along * along};
    const double axial {body.coefficients().grid_fin_axial.value(mach)};
    const double power {0.5 * air.atmosphere.density * 5.0 *
      std::abs(through) * (2.4 * across_squared + axial * through * through)};
    EXPECT_NEAR(-dot(force, velocity), power,
      1.0e-12 * air.atmosphere.density * std::pow(mach * sound, 3) * 15.0);
    // Along its span a lattice carries nothing.
    EXPECT_NEAR(dot(force, span), 0.0, 1.0e-12 * norm(force) + 1.0e-9);
  }
}

//------------------------------------------------------------------------------
// Heating
//------------------------------------------------------------------------------

/// The balance of the wall by bisection, from the flux function alone.
TEST(AerodynamicsTests, TheWallTemperatureBalancesTheFlux)
{
  const auto atmosphere = Atmosphere::Earth::us_standard_atmosphere_1976();
  const auto nose = StagnationPoint<double>::create(
    air_heating_coefficient, 4.5, 0.85);
  for (const double altitude : {0.0, 20.0e3, 50.0e3, 70.0e3, 85.0e3})
  {
    const auto air = atmosphere.state_at_altitude(altitude);
    for (const double airspeed : {0.0, 300.0, 2000.0, 7500.0, 11000.0})
    {
      double low {0.0};
      double high {1.0e5};
      for (int i {0}; i < 200; ++i)
      {
        const double middle {0.5 * (low + high)};
        const double net {nose.heat_flux(air, airspeed, middle) -
          0.85 * stefan_boltzmann_constant * std::pow(middle, 4)};
        (net > 0.0 ? low : high) = middle;
      }
      EXPECT_NEAR(nose.equilibrium_wall_temperature(air, airspeed), low,
        1.0e-12 * low) << altitude << " " << airspeed;
    }
  }
}

/// (38) in the terms its authors use: the flux over the driving enthalpy, times
/// the root of radius over pressure, is the constant of their Table II.
TEST(AerodynamicsTests, TheFluxHasTheConstantOfTheCorrelation)
{
  const auto air =
    Atmosphere::Earth::us_standard_atmosphere_1976().state_at_altitude(60.0e3);
  for (const double constant : {air_heating_coefficient,
    carbon_dioxide_heating_coefficient, nitrogen_heating_coefficient})
  {
    for (const double radius : {0.3, 4.5})
    {
      const double airspeed {6500.0};
      const double wall {1400.0};
      const double flux {StagnationPoint<double>::create(
        constant, radius, 0.8).heat_flux(air, airspeed, wall)};
      // Pressure and enthalpy behind a normal shock, from the gas itself.
      const double mach {airspeed / air.speed_of_sound};
      const double atmospheres {(air.pressure + 0.5 * air.density * airspeed *
        airspeed * stagnation_pressure_coefficient(mach, 1.4)) / 101325.0};
      const double heat_capacity {
        air.speed_of_sound * air.speed_of_sound / (0.4 * air.temperature)};
      const double enthalpy {0.5 * airspeed * airspeed +
        heat_capacity * (air.temperature - wall)};
      // 1976 and today have gas constants that differ by 1.7e-5 at most.
      EXPECT_NEAR(flux / enthalpy * std::sqrt(radius / atmospheres), constant,
        1.0e-4 * constant);
    }
  }
}

//------------------------------------------------------------------------------
// Single precision, limits and refusals
//------------------------------------------------------------------------------

TEST(AerodynamicsTests, SinglePrecisionGivesTheSameLoads)
{
  const Body body {starship_like_body()};
  const auto single = BodyAerodynamics<float>::create(
    9.0F, 50.0F, AerodynamicCoefficients<float>::published());
  Draws draws {29};
  for (const Regime& regime : regimes)
  {
    const Surroundings air {air_with_mean_free_path(regime.mean_free_path)};
    const AtmosphereState<double>& a {air.atmosphere};
    const auto f = [](const double x) {return static_cast<float>(x);};
    const auto thin = AerodynamicEnvironment<float>::create(
      AtmosphereState<float> {
        f(a.temperature), f(a.pressure), f(a.density), f(a.molar_mass),
        f(a.heat_capacity_ratio), f(a.speed_of_sound), f(a.dynamic_viscosity),
        f(a.mean_free_path)},
      f(air.wall_temperature));
    for (int i {0}; i < 20; ++i)
    {
      const Vector v {
        scale(draws.direction(), regime.mach * a.speed_of_sound)};
      const double slope {draws.between(-0.8, 0.8)};
      const Load load {body.strip_load(Strip::create(3.0, 2.0, 2.0, slope),
        LocalFlow<double>::uniform(v), air)};
      const auto rounded = single.strip_load(
        AerodynamicStrip<float>::create(3.0F, 2.0F, 2.0F, f(slope)),
        LocalFlow<float>::uniform({{f(v[0]), f(v[1]), f(v[2])}}), thin);
      const double size {norm(load.force)};
      for (int k {0}; k < 3; ++k)
      {
        EXPECT_NEAR(rounded.force[k], load.force[k], 3.0e-5 * size);
        EXPECT_NEAR(rounded.moment[k], load.moment[k], 6.0e-5 * size);
      }
    }
  }
}

TEST(AerodynamicsTests, AVacuumAndRestAreNotSpecial)
{
  const Body body {starship_like_body()};
  Surroundings nothing {air_with_mean_free_path(1.0)};
  nothing.atmosphere.density = 0.0;
  nothing.atmosphere.pressure = 0.0;
  nothing.atmosphere.mean_free_path = std::numeric_limits<double>::infinity();
  const Vector orbit {{4000.0, 100.0, 6500.0}};
  const Strip strip {Strip::create(3.0, 2.0, 2.0, -0.4)};
  const auto flap = FlapSurface<double>::create(
    6.0, 2.0, 3.0, 1.0, Vector {{0.0, 0.0, 0.0}}, Vector {{0.0, 1.0, 0.0}},
    Vector {{1.0, 0.0, 0.0}});
  const Vector zero {{0.0, 0.0, 0.0}};
  const Surroundings dense {air_with_mean_free_path(6.6e-8)};
  for (const auto& [air, velocity] : {
    std::pair<Surroundings, Vector> {nothing, orbit},
    std::pair<Surroundings, Vector> {dense, zero}})
  {
    const Load load {
      body.strip_load(strip, LocalFlow<double>::uniform(velocity), air)};
    expect_close(load.force, zero, 0.0);
    expect_close(load.moment, zero, 0.0);
    expect_close(body.end_face_load(
      EndFace<double>::create(0.0, 2.0, Facing::Aft), velocity,
      EngineExhaust<double>::none(), air).force, zero, 0.0);
    const FlapLoad<double> on_flap {body.flap_load(flap, 0.3, velocity, air)};
    expect_close(on_flap.load.force, zero, 0.0);
    EXPECT_EQ(on_flap.hinge_moment, 0.0);
  }
  // At rest the point where the force would act is the centroid.
  expect_close(flap.center_of_pressure(0.0, zero),
    Vector {{1.0, 0.0, 0.0}}, 0.0);
}

/// A number that went wrong upstream has to reach the caller. Zero load would
/// hide it.
TEST(AerodynamicsTests, WhatIsNotANumberShowsInEveryLoad)
{
  const Body body {starship_like_body()};
  const double nan {std::numeric_limits<double>::quiet_NaN()};
  const auto shown = [](const Vector& a)
  {
    return std::isnan(a[0]) || std::isnan(a[1]) || std::isnan(a[2]);
  };
  const Strip strip {Strip::create(3.0, 2.0, 2.0, -0.3)};
  const auto flap = FlapSurface<double>::create(
    6.0, 2.0, 3.0, 1.0, Vector {{0.0, 0.0, 0.0}}, Vector {{0.0, 1.0, 0.0}},
    Vector {{1.0, 0.0, 0.0}});
  const auto fin = GridFin<double>::create(
    3.0, Vector {{0.0, 0.0, 0.0}}, Vector {{0.0, 1.0, 0.0}});
  const auto triangles = triangulate_plate(
    Vector {{0.0, 0.0, 0.0}}, Vector {{1.0, 0.0, 0.0}},
    Vector {{0.0, 1.0, 1.0}}, 1, 1);
  for (const Regime& regime : regimes)
  {
    const Surroundings good {air_with_mean_free_path(regime.mean_free_path)};
    const double speed {regime.mach * good.atmosphere.speed_of_sound};
    for (int spoiled {0}; spoiled < 5; ++spoiled)
    {
      Vector velocity {{0.6 * speed, 0.1 * speed, 0.8 * speed}};
      Surroundings air {good};
      if (spoiled < 3)
      {
        velocity[spoiled] = nan;
        EXPECT_TRUE(shown(
          body.grid_fin_force(fin, 0.2, velocity, air))) << spoiled;
        EXPECT_TRUE(shown(newtonian_surface_load(
          triangles.data(), 4, velocity, 1.0, 1.8).force)) << spoiled;
      }
      else
      {
        (spoiled == 3 ? air.atmosphere.speed_of_sound :
          air.atmosphere.mean_free_path) = nan;
      }
      EXPECT_TRUE(shown(body.strip_load(
        strip, LocalFlow<double>::uniform(velocity), air).force)) <<
        spoiled << " " << regime.mach;
      EXPECT_TRUE(shown(body.flap_load(
        flap, 0.3, velocity, air).load.force)) << spoiled << " " << regime.mach;
      for (const Facing facing : {Facing::Aft, Facing::Forward})
      {
        EXPECT_TRUE(shown(body.end_face_load(
          EndFace<double>::create(0.0, 2.0, facing), velocity,
          EngineExhaust<double>::none(), air).force)) <<
          spoiled << " " << regime.mach;
      }
    }
  }
  AtmosphereState<double> air {air_with_mean_free_path(6.6e-8).atmosphere};
  air.density = nan;
  const auto nose = StagnationPoint<double>::create(0.1113, 4.5, 0.85);
  EXPECT_TRUE(std::isnan(nose.heat_flux(air, 7000.0, 900.0)));
  EXPECT_TRUE(std::isnan(nose.equilibrium_wall_temperature(air, 7000.0)));
}

TEST(AerodynamicsTests, ImpossibleShapesAreRefused)
{
  const double nan {std::numeric_limits<double>::quiet_NaN()};
  const double infinity {std::numeric_limits<double>::infinity()};
  using Error = std::invalid_argument;
  EXPECT_THROW(Strip::create(0.0, 0.0, 1.0, 0.0), Error);
  EXPECT_THROW(Strip::create(0.0, 1.0, 1.0, 2.1), Error);
  EXPECT_NO_THROW(Strip::create(0.0, 1.0, 1.0, -2.0));
  EXPECT_THROW(Strip::create(nan, 1.0, 1.0, 0.0), Error);
  EXPECT_THROW(Strip::create(0.0, 1.0, 1.0, nan), Error);
  EXPECT_THROW(Strip::between(1.0, 1.0, 1.0, 1.0), Error);
  EXPECT_THROW(Strip::between(0.0, 0.0, 1.0, 0.0), Error);
  EXPECT_THROW(Strip::between(0.0, -1.0, 1.0, 2.0), Error);
  EXPECT_THROW(Strip::between(0.0, 1.0, infinity, 1.0), Error);
  EXPECT_THROW(EndFace<double>::create(0.0, 0.0, Facing::Aft), Error);
  const std::array<double, 3> disordered {0.0, 2.0, 1.0};
  const std::array<double, 3> radii {1.0, 1.0, 1.0};
  EXPECT_THROW(strips_along_profile<double>(disordered, radii), Error);
  const std::array<double, 3> stations {0.0, 1.0, 2.0};
  EXPECT_THROW(
    triangulate_body_of_revolution<double>(stations, radii, 2), Error);
  const Vector x {{1.0, 0.0, 0.0}};
  const Vector y {{0.0, 1.0, 0.0}};
  const Vector zero {{0.0, 0.0, 0.0}};
  EXPECT_THROW(triangulate_plate(zero, x, y, 0, 1), Error);
  const auto flap = [&](const double area, const double chord,
    const Vector& axis, const Vector& edge)
  {
    return FlapSurface<double>::create(area, chord, 1.0, 0.5, zero, axis, edge);
  };
  EXPECT_NO_THROW(flap(1.0, 1.0, x, y));
  EXPECT_THROW(flap(0.0, 1.0, x, y), Error);
  EXPECT_THROW(flap(1.0, -1.0, x, y), Error);
  EXPECT_THROW(flap(1.0, 1.0, x, zero), Error);
  EXPECT_THROW(flap(1.0, 1.0, x, add_scaled(y, 0.01, x)), Error);
  EXPECT_THROW(GridFin<double>::create(1.0, zero, x), Error);
  EXPECT_THROW(GridFin<double>::create(nan, zero, y), Error);
  EXPECT_THROW(EngineExhaust<double>::create(-1.0, 0.0), Error);
  EXPECT_THROW(EngineExhaust<double>::create(1.0, infinity), Error);
  EXPECT_THROW(Body::create(0.0, 1.0,
    AerodynamicCoefficients<double>::published()), Error);
  const AtmosphereState<double> air {
    air_with_mean_free_path(1.0e-7).atmosphere};
  EXPECT_THROW(Surroundings::create(air, 0.0), Error);
  EXPECT_THROW(Surroundings::create(air, nan), Error);
  EXPECT_THROW(StagnationPoint<double>::create(0.0, 1.0, 0.8), Error);
  EXPECT_THROW(StagnationPoint<double>::create(0.1, 0.0, 0.8), Error);
  EXPECT_THROW(StagnationPoint<double>::create(0.1, 1.0, 1.1), Error);
}
