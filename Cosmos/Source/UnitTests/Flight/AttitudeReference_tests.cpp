#include "Flight/Guidance/AttitudeReference.h"
#include "Flight/Guidance/EngineCapability.h"
#include "Flight/Guidance/NavigationState.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>

using namespace Algebra::FixedSize;
using namespace Flight::Guidance;

namespace GoogleUnitTests
{
namespace Flight
{

static_assert(std::is_trivially_copyable_v<NavigationState<double>>);
static_assert(std::is_trivially_copyable_v<EngineCapability<double>>);

namespace
{

constexpr std::array<Vector3<double>, 3> axes {{
  {{1.0, 0.0, 0.0}},
  {{0.0, 1.0, 0.0}},
  {{0.0, 0.0, 1.0}}}};

/// q and -q are one rotation.
double rotation_difference(
  const Quaternion<double>& a,
  const Quaternion<double>& b)
{
  const Matrix3<double> ra {rotation_matrix(a)};
  const Matrix3<double> rb {rotation_matrix(b)};
  double worst {0.0};
  for (int i {0}; i < 3; ++i)
  {
    for (int j {0}; j < 3; ++j)
    {
      worst = std::max(worst, std::abs(ra[i][j] - rb[i][j]));
    }
  }
  return worst;
}

} // namespace

/// Flight along inertial X with Z up, as elementary turns. Upright flight at
/// zero angle of attack has the heat shield down, half a turn about X. The
/// angle of attack turns the body about its own y; the bank turns everything
/// about the velocity, right-handed.
TEST(AttitudeReferenceTests, IsAProductOfThreeElementaryTurns)
{
  const Vector3<double> velocity {{250.0, 0.0, 0.0}};
  const Vector3<double> up {{0.0, 0.0, 1.0}};
  const Quaternion<double> shield_down {
    quaternion_from_axis_angle(axes[0], std::numbers::pi)};
  for (const double alpha : {-1.0, 0.0, 0.4, 1.3, 2.9})
  {
    for (const double bank : {-3.0, -0.8, 0.0, 1.0, 2.2})
    {
      const Quaternion<double> expected {hamilton_product(
        quaternion_from_axis_angle(axes[0], bank),
        hamilton_product(
          shield_down, quaternion_from_axis_angle(axes[1], alpha)))};
      EXPECT_LT(
        rotation_difference(
          attitude_from_wind_angles(velocity, up, alpha, bank), expected),
        1.0e-15);
    }
  }
}

/// No direction in space is special: turning velocity and vertical together
/// turns the attitude by the same rotation. With the test above this fixes the
/// function for every velocity and vertical.
TEST(AttitudeReferenceTests, TurnsWithItsInputs)
{
  const Vector3<double> velocity {{250.0, 0.0, 40.0}};
  const Vector3<double> up {{0.1, 0.0, 1.0}};
  const Vector3<double> turn_axis {{0.48, -0.6, 0.64}};
  for (const double turn : {0.3, 1.9, 4.4})
  {
    const Quaternion<double> q {quaternion_from_axis_angle(turn_axis, turn)};
    const Matrix3<double> r {rotation_matrix(q)};
    const Vector3<double> turned_velocity {matrix_vector_product(r, velocity)};
    const Vector3<double> turned_up {matrix_vector_product(r, up)};
    EXPECT_LT(
      rotation_difference(
        attitude_from_wind_angles(turned_velocity, turned_up, 1.1, -0.6),
        hamilton_product(q, attitude_from_wind_angles(velocity, up, 1.1, -0.6))),
      2.0e-15);
    EXPECT_LT(
      rotation_difference(
        attitude_from_nose(turned_velocity, turned_up),
        hamilton_product(q, attitude_from_nose(velocity, up))),
      2.0e-15);
  }
}

/// Pointing the nose is flying at zero angle of attack with the shield turned
/// over: without bank the shield faces down.
TEST(AttitudeReferenceTests, TheTwoConstructionsAgreeAtZeroAngleOfAttack)
{
  const Vector3<double> velocity {{-800.0, 310.0, 95.0}};
  const Vector3<double> up {{0.2, -0.3, 0.9}};
  EXPECT_LT(
    rotation_difference(
      attitude_from_wind_angles(velocity, up, 0.0, 0.0),
      attitude_from_nose(velocity, scale(up, -1.0))),
    1.0e-15);
}

TEST(AttitudeReferenceTests, TheBankAngleComesBack)
{
  const Vector3<double> velocity {{-1200.0, -2100.0, 640.0}};
  const Vector3<double> up {{-0.48, 0.6, 0.64}};
  for (const double alpha : {0.05, 0.9, 2.0})
  {
    for (const double bank : {-3.0, -0.2, 0.0, 1.1, 3.1})
    {
      EXPECT_NEAR(
        bank_angle(
          attitude_from_wind_angles(velocity, up, alpha, bank), velocity, up),
        bank,
        1.0e-13);
    }
  }
}

TEST(AttitudeReferenceTests, AReferenceAlongTheAxisStillGivesAUnitPerpendicular)
{
  for (const Vector3<double>& axis : axes)
  {
    for (const double length : {-3.0, 0.0, 5.0})
    {
      const Vector3<double> found {
        closest_perpendicular(axis, scale(axis, length))};
      EXPECT_EQ(dot(found, axis), 0.0);
      EXPECT_EQ(norm(found), 1.0);
    }
  }
}

TEST(EngineCapabilityTests, ThrottleAndThrustAreInverseInsideTheRange)
{
  // Round numbers for the test, not the data of an engine.
  const EngineCapability<double> engines {
    make_engine_capability(7.5e6, 4.0, 2.1e3, 0.4, 1.0)};
  EXPECT_NEAR(
    engines.throttle_for_thrust(engines.thrust(0.7, 101325.0), 101325.0),
    0.7,
    1.0e-15);
  EXPECT_EQ(engines.throttle_for_thrust(0.0, 0.0), 0.4);
  EXPECT_EQ(engines.throttle_for_thrust(1.0e9, 0.0), 1.0);
  EXPECT_NEAR(
    engines.thrust(0.5, 0.0),
    0.5 * engines.mass_flow * engines.vacuum_exhaust_velocity(),
    1.0e-9);
}

TEST(EngineCapabilityTests, RefusesWhatNoEngineCanBe)
{
  const double nan {std::numeric_limits<double>::quiet_NaN()};
  const auto refuses = [](const std::array<double, 5>& x)
  {
    EXPECT_THROW(
      make_engine_capability(x[0], x[1], x[2], x[3], x[4]),
      std::invalid_argument);
  };
  refuses({0.0, 4.0, 2.1e3, 0.4, 1.0});
  refuses({nan, 4.0, 2.1e3, 0.4, 1.0});
  refuses({7.5e6, -4.0, 2.1e3, 0.4, 1.0});
  refuses({7.5e6, 4.0, 0.0, 0.4, 1.0});
  refuses({7.5e6, 4.0, 2.1e3, 0.0, 1.0});
  refuses({7.5e6, 4.0, 2.1e3, 1.1, 1.0});
}

} // namespace Flight
} // namespace GoogleUnitTests
