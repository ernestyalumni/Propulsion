#include "Astrodynamics/ForceModel.h"

#include "gtest/gtest.h"

#include <cmath>

using Algebra::Modules::Vectors::Vector3;
using Astrodynamics::Ephemeris::astronomical_unit_km;
using Astrodynamics::ForceModel::DragForce;
using Astrodynamics::ForceModel::RadiationForce;
using Astrodynamics::ForceModel::RicThrust;
using Astrodynamics::ForceModel::ThirdBody;
using Astrodynamics::ForceModel::apply_impulsive_thrust;
using Astrodynamics::ForceModel::cowell_acceleration;
using Astrodynamics::ForceModel::drag_acceleration;
using Astrodynamics::ForceModel::point_mass_acceleration;

TEST(ForceModel, PointMassPointsAtTheOrigin)
{
  const Vector3<double> position {7000.0, 0.0, 0.0};
  const Vector3<double> acceleration {point_mass_acceleration(position, 398600.4415)};
  EXPECT_NEAR(acceleration.x(), -398600.4415 / (7000.0 * 7000.0), 1e-12);
  EXPECT_NEAR(acceleration.y(), 0.0, 1e-15);
  EXPECT_NEAR(acceleration.z(), 0.0, 1e-15);
}

TEST(ForceModel, DragHandValue)
{
  const Vector3<double> position {7000.0, 0.0, 0.0};
  const Vector3<double> velocity {0.0, 7.5, 0.0};
  const DragForce<double> drag {1.0e-12, 2.2, 10.0, 1000.0, {}};
  const Vector3<double> acceleration {drag_acceleration(position, velocity, drag)};
  const double speed_m_s = 7500.0;
  const double expected = -0.5 * 1.0e-12 * 2.2 * 10.0 / 1000.0 * speed_m_s * 7.5;
  EXPECT_NEAR(acceleration.y(), expected, 1e-18);
  EXPECT_NEAR(acceleration.x(), 0.0, 1e-18);
}

TEST(ForceModel, SumAddsEachContribution)
{
  const Vector3<double> position {7000.0, 0.0, 0.0};
  const Vector3<double> velocity {0.0, 7.5, 0.0};
  const double mu = 398600.4415;
  const DragForce<double> drag {1.0e-12, 2.2, 10.0, 1000.0, {}};
  const ThirdBody<double> moon {4902.799, Vector3<double>{0.0, 384400.0, 0.0}};
  const RicThrust<double> thrust {Vector3<double>{0.1, 0.0, 0.0}, 10.0};
  const Vector3<double> total {cowell_acceleration(position, velocity, mu, drag, {}, {}, moon, thrust)};
  const Vector3<double> gravity {point_mass_acceleration(position, mu)};
  const Vector3<double> drag_only {drag_acceleration(position, velocity, drag)};
  const Vector3<double> moon_only {Astrodynamics::SatelliteModels::third_body_acceleration(
    position, moon.position_km, moon.gravitational_parameter)};
  EXPECT_NEAR(total.x(), gravity.x() + drag_only.x() + moon_only.x() + 0.01, 1e-12);
  EXPECT_NEAR(total.y(), gravity.y() + drag_only.y() + moon_only.y(), 1e-12);
  EXPECT_NEAR(total.z(), 0.0, 1e-12);
}

TEST(ForceModel, RadiationIsAwayFromTheSunWhenLit)
{
  const Vector3<double> position {7000.0, 0.0, 0.0};
  RadiationForce<double> radiation {};
  radiation.reflectivity = 1.2;
  radiation.area_m2 = 10.0;
  radiation.mass_kg = 1000.0;
  radiation.sun_position_km = Vector3<double>{astronomical_unit_km<double>(), 0.0, 0.0};
  radiation.eclipse = false;
  const Vector3<double> acceleration {cowell_acceleration(
    position, Vector3<double>{0.0, 7.5, 0.0}, 398600.4415, {}, radiation)};
  const Vector3<double> gravity {point_mass_acceleration(position, 398600.4415)};
  const double distance = astronomical_unit_km<double>() - 7000.0;
  const double pressure = 4.56e-6 * std::pow(astronomical_unit_km<double>() / distance, 2.0);
  const double expected_km_s2 = -(pressure * 1.2 * 10.0 / 1000.0) / 1000.0;
  EXPECT_LT(acceleration.x() - gravity.x(), 0.0);
  EXPECT_NEAR(acceleration.x() - gravity.x(), expected_km_s2, 1e-16);
}

TEST(ForceModel, NightSideRadiationVanishes)
{
  const Vector3<double> position {-7000.0, 0.0, 0.0};
  RadiationForce<double> radiation {};
  radiation.reflectivity = 1.2;
  radiation.area_m2 = 10.0;
  radiation.mass_kg = 1000.0;
  radiation.sun_position_km = Vector3<double>{astronomical_unit_km<double>(), 0.0, 0.0};
  const Vector3<double> acceleration {cowell_acceleration(
    position, Vector3<double>{0.0, -7.5, 0.0}, 398600.4415, {}, radiation)};
  const Vector3<double> gravity {point_mass_acceleration(position, 398600.4415)};
  EXPECT_NEAR((acceleration - gravity).norm(), 0.0, 1e-15);
}

TEST(ForceModel, ImpulsiveThrustAddsTheRadialComponent)
{
  const Vector3<double> position {7000.0, 0.0, 0.0};
  const Vector3<double> velocity {0.0, 7.5, 0.0};
  const Vector3<double> updated {apply_impulsive_thrust(
    position, velocity, Vector3<double>{0.01, 0.0, 0.0})};
  EXPECT_NEAR(updated.x(), 0.01, 1e-15);
  EXPECT_NEAR(updated.y(), 7.5, 1e-15);
}

TEST(ForceModel, ZeroDurationThrustDoesNotAccelerate)
{
  const Vector3<double> position {7000.0, 0.0, 0.0};
  const Vector3<double> velocity {0.0, 7.5, 0.0};
  const RicThrust<double> thrust {Vector3<double>{1.0, 0.0, 0.0}, 0.0};
  const Vector3<double> acceleration {cowell_acceleration(
    position, velocity, 398600.4415, {}, {}, {}, {}, thrust)};
  EXPECT_NEAR(
    (acceleration - point_mass_acceleration(position, 398600.4415)).norm(), 0.0, 1e-15);
  EXPECT_THROW(point_mass_acceleration(Vector3<double>{}, 1.0), std::invalid_argument);
  EXPECT_THROW(
    drag_acceleration(position, velocity, DragForce<double>{-1.0, 1.0, 1.0, 1.0, {}}),
    std::invalid_argument);
}
