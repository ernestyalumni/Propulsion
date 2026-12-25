#include "Algebra/FixedSize/FixedSize.h"
#include "Numerical/ODE/StateVector.h"

#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <type_traits>

using namespace Algebra::FixedSize;

namespace GoogleUnitTests
{
namespace FixedSize
{

// A CUDA kernel receives these by memcpy.
static_assert(std::is_trivially_copyable_v<Vector3<double>>);
static_assert(std::is_trivially_copyable_v<Matrix3<double>>);
static_assert(std::is_trivially_copyable_v<Quaternion<double>>);
static_assert(std::is_standard_layout_v<Matrix3<float>>);

TEST(FixedSizeTests, AQuarterTurnAboutZTakesXToY)
{
  const Quaternion<double> q {quaternion_from_axis_angle(
    Vector3<double> {{0.0, 0.0, 1.0}},
    std::numbers::pi / 2.0)};
  const Vector3<double> turned {
    matrix_vector_product(rotation_matrix(q), Vector3<double> {{1.0, 0.0, 0.0}})};

  EXPECT_NEAR(turned[0], 0.0, 1.0e-15);
  EXPECT_NEAR(turned[1], 1.0, 1.0e-15);
  EXPECT_NEAR(turned[2], 0.0, 1.0e-15);
}

TEST(FixedSizeTests, TheQuaternionDoubleCoversTheRotation)
{
  const Vector3<double> axis {{0.48, -0.6, 0.64}};
  for (const double angle : {0.0, 0.3, 1.5, 2.9, 3.1, -2.0})
  {
    const Quaternion<double> q {quaternion_from_axis_angle(axis, angle)};
    const Quaternion<double> minus {{-q[0], -q[1], -q[2], -q[3]}};
    const Matrix3<double> r {rotation_matrix(q)};
    const Matrix3<double> r_minus {rotation_matrix(minus)};
    const Quaternion<double> back {quaternion_from_rotation_matrix(r)};
    for (int i {0}; i < 3; ++i)
    {
      for (int j {0}; j < 3; ++j)
      {
        EXPECT_EQ(r[i][j], r_minus[i][j]);
      }
    }
    EXPECT_NEAR(
      std::abs(q[0] * back[0] + q[1] * back[1] + q[2] * back[2] + q[3] * back[3]),
      1.0,
      1.0e-14);
  }
}

TEST(FixedSizeTests, HatIsTheCrossProductAndTheTransposeInvertsARotation)
{
  const Vector3<double> a {{0.3, -1.2, 2.0}};
  const Vector3<double> b {{1.1, 0.7, -0.4}};
  const Vector3<double> by_hat {matrix_vector_product(hat(a), b)};
  const Vector3<double> by_cross {cross(a, b)};
  const Matrix3<double> r {rotation_matrix(
    quaternion_from_axis_angle(Vector3<double> {{0.48, -0.6, 0.64}}, 2.2))};
  const Vector3<double> back {
    transpose_vector_product(r, matrix_vector_product(r, a))};
  for (int i {0}; i < 3; ++i)
  {
    EXPECT_EQ(by_hat[i], by_cross[i]);
    EXPECT_NEAR(back[i], a[i], 1.0e-15);
  }
}

struct Oscillator
{
  double x;
  double v;

  Oscillator add_scaled(const double factor, const Oscillator& direction) const
  {
    return Oscillator {x + factor * direction.x, v + factor * direction.v};
  }
};

TEST(StateVectorTests, RungeKutta4ConvergesAtFourthOrderOnAStruct)
{
  const auto f = [](const double, const Oscillator& y)
  {
    return Oscillator {y.v, -y.x};
  };
  const auto error = [&f](const int steps)
  {
    const double h {2.0 / steps};
    Oscillator y {1.0, 0.0};
    for (int n {0}; n < steps; ++n)
    {
      y = Numerical::ODE::runge_kutta_4_step_state(f, n * h, y, h);
    }
    return std::hypot(y.x - std::cos(2.0), y.v + std::sin(2.0));
  };

  EXPECT_NEAR(std::log2(error(20) / error(40)), 4.0, 0.1);
}

} // namespace FixedSize
} // namespace GoogleUnitTests
