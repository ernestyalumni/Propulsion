#include "Astrodynamics/RelativeMotion.h"

#include "gtest/gtest.h"

#include <cmath>

using Algebra::Modules::Vectors::Vector3;
using Astrodynamics::RelativeMotion::CwState;
using Astrodynamics::RelativeMotion::clohessy_wiltshire;
using Astrodynamics::RelativeMotion::deputy_position;
using Astrodynamics::RelativeMotion::mean_motion;
using Astrodynamics::RelativeMotion::relative_state;
using Astrodynamics::RelativeMotion::ric_basis;
using Astrodynamics::RelativeMotion::ric_to_inertial;

namespace
{

Vector3<double> difference(const Vector3<double>& left, const Vector3<double>& right)
{
  return left - right;
}

} // namespace

TEST(RelativeMotion, BasisOfACircularChiefIsTheCoordinateAxes)
{
  const auto basis = ric_basis(Vector3<double>{7000.0, 0.0, 0.0}, Vector3<double>{0.0, 7.5, 0.0});
  EXPECT_NEAR(basis.radial.x(), 1.0, 1e-15);
  EXPECT_NEAR(basis.intrack.y(), 1.0, 1e-15);
  EXPECT_NEAR(basis.crosstrack.z(), 1.0, 1e-15);
  EXPECT_NEAR(basis.radial.dot(basis.intrack), 0.0, 1e-15);
}

TEST(RelativeMotion, DeputyRoundTrip)
{
  const Vector3<double> chief_r {7000.0, 10.0, -20.0};
  const Vector3<double> chief_v {-0.1, 7.5, 0.2};
  const Vector3<double> deputy_r {7001.0, 12.0, -19.0};
  const Vector3<double> deputy_v {-0.12, 7.4, 0.25};
  const auto relative = relative_state(chief_r, chief_v, deputy_r, deputy_v, 0.001);
  const Vector3<double> back {deputy_position(chief_r, chief_v, relative.position)};
  EXPECT_NEAR(difference(back, deputy_r).norm(), 0.0, 1e-9);
}

TEST(RelativeMotion, ClohessyWiltshireIsTheIdentityAtZeroTime)
{
  const CwState<double> initial {1.0, -2.0, 0.5, 0.01, -0.02, 0.003};
  const CwState<double> next {clohessy_wiltshire(initial, 0.001, 0.0)};
  EXPECT_NEAR(next.radial, initial.radial, 1e-15);
  EXPECT_NEAR(next.intrack, initial.intrack, 1e-15);
  EXPECT_NEAR(next.crosstrack, initial.crosstrack, 1e-15);
  EXPECT_NEAR(next.radial_rate, initial.radial_rate, 1e-15);
  EXPECT_NEAR(next.intrack_rate, initial.intrack_rate, 1e-15);
  EXPECT_NEAR(next.crosstrack_rate, initial.crosstrack_rate, 1e-15);
}

TEST(RelativeMotion, NeighboringCircularRateIsAnEquilibrium)
{
  const double rate = 0.001;
  const double radial = 2.0;
  const CwState<double> initial {radial, 0.0, 0.0, 0.0, -1.5 * rate * radial, 0.0};
  const CwState<double> next {clohessy_wiltshire(initial, rate, 40.0)};
  EXPECT_NEAR(next.radial, radial, 1e-12);
  EXPECT_NEAR(next.radial_rate, 0.0, 1e-14);
  EXPECT_NEAR(next.intrack_rate, initial.intrack_rate, 1e-14);
  EXPECT_NEAR(next.intrack, initial.intrack_rate * 40.0, 1e-12);
}

TEST(RelativeMotion, MapDerivativeMatchesTheLinearEquation)
{
  const double rate = 0.001;
  const CwState<double> initial {1.0, -2.0, 0.5, 0.01, -0.02, 0.003};
  const double step = 1e-3;
  const CwState<double> next {clohessy_wiltshire(initial, rate, step)};
  EXPECT_NEAR((next.radial - initial.radial) / step, initial.radial_rate, 1e-6);
  EXPECT_NEAR((next.intrack - initial.intrack) / step, initial.intrack_rate, 1e-6);
  EXPECT_NEAR((next.crosstrack - initial.crosstrack) / step, initial.crosstrack_rate, 1e-8);
  const double radial_acceleration =
    2.0 * rate * initial.intrack_rate + 3.0 * rate * rate * initial.radial;
  const double intrack_acceleration = -2.0 * rate * initial.radial_rate;
  const double crosstrack_acceleration = -rate * rate * initial.crosstrack;
  EXPECT_NEAR((next.radial_rate - initial.radial_rate) / step, radial_acceleration, 1e-8);
  EXPECT_NEAR((next.intrack_rate - initial.intrack_rate) / step, intrack_acceleration, 1e-8);
  EXPECT_NEAR(
    (next.crosstrack_rate - initial.crosstrack_rate) / step, crosstrack_acceleration, 1e-9);
}

TEST(RelativeMotion, SampleStateAtOneHundredSeconds)
{
  const CwState<double> initial {1.0, -2.0, 0.5, 0.01, -0.02, 0.003};
  const CwState<double> next {clohessy_wiltshire(initial, 0.001, 100.0)};
  EXPECT_NEAR(next.radial, 1.813488281755237, 1e-12);
  EXPECT_NEAR(next.intrack, -4.087589526304766, 1e-12);
  EXPECT_NEAR(next.crosstrack, 0.7970023325794974, 1e-12);
  EXPECT_NEAR(next.radial_rate, 0.006256205236847617, 1e-12);
  EXPECT_NEAR(next.intrack_rate, -0.021626976563510474, 1e-12);
  EXPECT_NEAR(next.crosstrack_rate, 0.0029350957875106634, 1e-12);
}

TEST(RelativeMotion, MeanMotionOfAUnitOrbit)
{
  EXPECT_NEAR(mean_motion(1.0, 1.0), 1.0, 1e-15);
  EXPECT_THROW(mean_motion(0.0, 1.0), std::invalid_argument);
  EXPECT_THROW(ric_basis(Vector3<double>{}, Vector3<double>{0.0, 1.0, 0.0}), std::invalid_argument);
  EXPECT_THROW(
    clohessy_wiltshire(CwState<double>{}, 0.0, 1.0), std::invalid_argument);
}

TEST(RelativeMotion, ThrustDirectionOnTheRadialAxis)
{
  const auto basis = ric_basis(Vector3<double>{7000.0, 0.0, 0.0}, Vector3<double>{0.0, 7.5, 0.0});
  const Vector3<double> inertial {ric_to_inertial(basis, Vector3<double>{0.1, -0.2, 0.3})};
  EXPECT_NEAR(inertial.x(), 0.1, 1e-15);
  EXPECT_NEAR(inertial.y(), -0.2, 1e-15);
  EXPECT_NEAR(inertial.z(), 0.3, 1e-15);
}
