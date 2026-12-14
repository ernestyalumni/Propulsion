#include "Astrodynamics/Numerics.h"

#include "gtest/gtest.h"

#include <cmath>
#include <vector>

using Astrodynamics::Numerics::Vector3;
using Astrodynamics::Numerics::chebyshev_value;
using Astrodynamics::Numerics::downhill_simplex;
using Astrodynamics::Numerics::exponential_smooth;
using Astrodynamics::Numerics::golden_section;
using Astrodynamics::Numerics::hermite_cubic;
using Astrodynamics::Numerics::lagrange_sample;
using Astrodynamics::Numerics::lagrange_value_and_rate;
using Astrodynamics::Numerics::verlet_from_nearest;

namespace
{

double chebyshev_polynomial(const std::size_t order, const double x)
{
  if (order == 0)
  {
    return 1.0;
  }
  if (order == 1)
  {
    return x;
  }
  double previous {1.0};
  double current {x};
  for (std::size_t degree {2}; degree <= order; ++degree)
  {
    const double next {2.0 * x * current - previous};
    previous = current;
    current = next;
  }
  return current;
}

} // namespace

namespace GoogleUnitTests
{
namespace Astrodynamics
{
namespace Numerics
{

//------------------------------------------------------------------------------
/// Clenshaw against the direct sum, including the c0/2 convention.
//------------------------------------------------------------------------------
TEST(ChebyshevTests, ClenshawMatchesTheDirectSum)
{
  const std::vector<double> coefficients {2.0, 3.0, 4.0, 5.0};
  constexpr double start {0.0};
  constexpr double end {4.0};
  constexpr double time {3.0};
  const double x {
    (time - 0.5 * (end + start)) / (0.5 * (end - start))};
  double direct {0.5 * coefficients[0]};
  for (std::size_t order {1}; order < coefficients.size(); ++order)
  {
    direct += coefficients[order] * chebyshev_polynomial(order, x);
  }
  EXPECT_NEAR(
    chebyshev_value(coefficients, time, start, end),
    direct,
    1.0e-12);
}

//------------------------------------------------------------------------------
/// Endpoints reproduce position and velocity. A linear segment is exact.
//------------------------------------------------------------------------------
TEST(HermiteTests, EndpointsAndLinearMidpoint)
{
  const Vector3 position_0 {1.0, -2.0, 0.5};
  const Vector3 velocity_0 {0.25, 0.5, -1.0};
  const Vector3 position_1 {-3.0, 4.0, 1.5};
  const Vector3 velocity_1 {1.0, -0.5, 0.25};
  const auto start {hermite_cubic(
    0.0, position_0, velocity_0, 2.0, position_1, velocity_1, 0.0)};
  const auto finish {hermite_cubic(
    0.0, position_0, velocity_0, 2.0, position_1, velocity_1, 2.0)};
  EXPECT_LT((start.position - position_0).norm(), 1.0e-15);
  EXPECT_LT((start.velocity - velocity_0).norm(), 1.0e-15);
  EXPECT_LT((finish.position - position_1).norm(), 1.0e-12);
  EXPECT_LT((finish.velocity - velocity_1).norm(), 1.0e-12);

  const Vector3 linear_0 {0.0, 0.0, 0.0};
  const Vector3 linear_velocity {1.0, 0.0, 0.0};
  const Vector3 linear_1 {2.0, 0.0, 0.0};
  const auto midpoint {hermite_cubic(
    0.0, linear_0, linear_velocity, 2.0, linear_1, linear_velocity, 1.0)};
  EXPECT_NEAR(midpoint.position.x(), 1.0, 1.0e-15);
  EXPECT_NEAR(midpoint.position.y(), 0.0, 1.0e-15);
  EXPECT_NEAR(midpoint.velocity.x(), 1.0, 1.0e-15);
}

//------------------------------------------------------------------------------
/// Nodes 0, 1, 2 of t^2 recover f(1.5) = 2.25, using all three nodes.
//------------------------------------------------------------------------------
TEST(LagrangeTests, QuadraticUsesEveryNode)
{
  const std::vector<double> times {0.0, 1.0, 2.0};
  const std::vector<double> values {0.0, 1.0, 4.0};
  const auto sample {lagrange_value_and_rate(times, values, 1.5)};
  EXPECT_NEAR(sample.value, 2.25, 1.0e-12);
  EXPECT_NEAR(sample.rate, 3.0, 1.0e-12);
  const std::vector<Vector3> positions {
    Vector3 {0.0, 0.0, 0.0},
    Vector3 {1.0, 0.0, 0.0},
    Vector3 {4.0, 0.0, 0.0}};
  const auto state {lagrange_sample(times, positions, 1.5)};
  EXPECT_NEAR(state.position.x(), 2.25, 1.0e-12);
}

TEST(VerletTests, OneStepFromTheCachedState)
{
  const std::vector<double> times {0.0};
  const std::vector<Vector3> positions {Vector3 {1.0, 0.0, 0.0}};
  const std::vector<Vector3> velocities {Vector3 {0.0, 1.0, 0.0}};
  const auto held {
    verlet_from_nearest(times, positions, velocities, 1.0, 0.0)};
  EXPECT_LT((held.position - positions[0]).norm(), 1.0e-15);
  const auto stepped {
    verlet_from_nearest(times, positions, velocities, 1.0, 1.0)};
  EXPECT_NEAR(stepped.position.x(), 0.5, 1.0e-12);
  EXPECT_NEAR(stepped.position.y(), 1.0, 1.0e-12);
  EXPECT_NEAR(stepped.position.z(), 0.0, 1.0e-12);
}

TEST(NelderMeadTests, QuadraticMinimumFromTheOrigin)
{
  const std::vector<double> point {downhill_simplex(
    [](const std::vector<double>& x)
    {
      return (x[0] - 1.0) * (x[0] - 1.0) + (x[1] + 2.0) * (x[1] + 2.0);
    },
    std::vector<double> {0.0, 0.0},
    0.01,
    1.0e-12,
    1.0e-12,
    10000,
    false)};
  EXPECT_NEAR(point[0], 1.0, 1.0e-4);
  EXPECT_NEAR(point[1], -2.0, 1.0e-4);
}

TEST(GoldenSectionTests, ParabolaOnTheUnitInterval)
{
  const double location {golden_section(
    [](const double x) { return (x - 0.3) * (x - 0.3); },
    0.0,
    1.0,
    1.0e-8,
    false)};
  EXPECT_NEAR(location, 0.3, 1.0e-6);
}

TEST(ExponentialSmoothingTests, ConstantSeriesStaysConstant)
{
  const std::vector<double> samples {1.0, 1.0, 1.0};
  for (const double alpha : {0.2, 0.5, 0.8})
  {
    const std::vector<double> smoothed {exponential_smooth(samples, alpha)};
    ASSERT_EQ(smoothed.size(), 3u);
    EXPECT_DOUBLE_EQ(smoothed[0], 1.0);
    EXPECT_DOUBLE_EQ(smoothed[1], 1.0);
    EXPECT_DOUBLE_EQ(smoothed[2], 1.0);
  }
}

} // namespace Numerics
} // namespace Astrodynamics
} // namespace GoogleUnitTests
