#include "Astrodynamics/SatelliteModels.h"

#include "gtest/gtest.h"

#include <cmath>
#include <numbers>

using Algebra::Modules::Vectors::Vector3;
using Astrodynamics::SatelliteModels::ClassicalElements;
using Astrodynamics::SatelliteModels::EquinoctialElements;
using Astrodynamics::SatelliteModels::HohmannBurn;
using Astrodynamics::SatelliteModels::atmosphere_relative_velocity;
using Astrodynamics::SatelliteModels::classical_from_equinoctial;
using Astrodynamics::SatelliteModels::equinoctial_from_classical;
using Astrodynamics::SatelliteModels::exponential_density;
using Astrodynamics::SatelliteModels::gibbs_velocity;
using Astrodynamics::SatelliteModels::greenwich_mean_sidereal_time;
using Astrodynamics::SatelliteModels::harris_priester_density;
using Astrodynamics::SatelliteModels::hohmann_transfer;
using Astrodynamics::SatelliteModels::inverse_square_pressure;
using Astrodynamics::SatelliteModels::solar_lighting_fraction;
using Astrodynamics::SatelliteModels::solar_radiation_acceleration;
using Astrodynamics::SatelliteModels::tdb_minus_tt_seconds;
using Astrodynamics::SatelliteModels::terrestrial_minus_atomic_seconds;
using Astrodynamics::SatelliteModels::third_body_acceleration;

namespace
{

double wrap_signed_pi(const double angle)
{
  const double turn {2.0 * std::numbers::pi};
  double wrapped {std::fmod(angle + std::numbers::pi, turn)};
  if (wrapped < 0.0)
  {
    wrapped += turn;
  }
  return wrapped - std::numbers::pi;
}

} // namespace

TEST(SatelliteModels, ThirdBodyVanishesAtTheCentralBody)
{
  const Vector3<double> position {0.0, 0.0, 0.0};
  const Vector3<double> body {4.0, 0.0, 0.0};
  const Vector3<double> acceleration {third_body_acceleration(position, body, 8.0)};
  EXPECT_NEAR(acceleration.x(), 0.0, 1e-15);
  EXPECT_NEAR(acceleration.y(), 0.0, 1e-15);
  EXPECT_NEAR(acceleration.z(), 0.0, 1e-15);
}

TEST(SatelliteModels, ThirdBodyMatchesThePointMassDifference)
{
  const Vector3<double> position {1.0, 0.0, 0.0};
  const Vector3<double> body {4.0, 0.0, 0.0};
  const Vector3<double> acceleration {third_body_acceleration(position, body, 1.0)};
  EXPECT_NEAR(acceleration.x(), 7.0 / 144.0, 1e-15);
  EXPECT_NEAR(acceleration.y(), 0.0, 1e-15);
  EXPECT_NEAR(acceleration.z(), 0.0, 1e-15);
}

TEST(SatelliteModels, ThirdBodyRejectsACoincidence)
{
  const Vector3<double> position {1.0, 2.0, 3.0};
  EXPECT_THROW(
    third_body_acceleration(position, position, 1.0),
    std::invalid_argument);
}

TEST(SatelliteModels, HohmannBetweenUnitRadii)
{
  const HohmannBurn burn {hohmann_transfer(1.0, 1.0, 4.0)};
  EXPECT_NEAR(burn.departure_delta_v, 0.2649110640673518, 1e-15);
  EXPECT_NEAR(burn.arrival_delta_v, 0.18377223398316206, 1e-15);
  EXPECT_NEAR(burn.time_of_flight, 12.418235332245125, 1e-12);
}

TEST(SatelliteModels, HohmannToTheSameRadiusIsACoast)
{
  const HohmannBurn burn {hohmann_transfer(1.0, 2.0, 2.0)};
  EXPECT_NEAR(burn.departure_delta_v, 0.0, 1e-15);
  EXPECT_NEAR(burn.arrival_delta_v, 0.0, 1e-15);
  EXPECT_NEAR(
    burn.time_of_flight,
    std::numbers::pi * std::sqrt(8.0),
    1e-12);
}

TEST(SatelliteModels, HohmannRejectsANonpositiveRadius)
{
  EXPECT_THROW(hohmann_transfer(1.0, -1.0, 2.0), std::invalid_argument);
}

TEST(SatelliteModels, EquinoctialRoundTrip)
{
  const ClassicalElements classical {
    7000.0e3,
    0.1,
    0.3,
    0.4,
    0.5,
    0.6,
    3.986004415e14};
  const EquinoctialElements equinoctial {equinoctial_from_classical(classical)};
  EXPECT_EQ(equinoctial.direct_factor, 1);
  const double node_and_periapsis {0.5 + 0.4};
  EXPECT_NEAR(equinoctial.a_f, 0.1 * std::cos(node_and_periapsis), 1e-15);
  EXPECT_NEAR(equinoctial.a_g, 0.1 * std::sin(node_and_periapsis), 1e-15);
  EXPECT_NEAR(equinoctial.mean_longitude, node_and_periapsis + 0.6, 1e-15);
  const ClassicalElements recovered {classical_from_equinoctial(equinoctial)};
  EXPECT_NEAR(recovered.semimajor_axis, classical.semimajor_axis, 1e-6);
  EXPECT_NEAR(recovered.eccentricity, classical.eccentricity, 1e-15);
  EXPECT_NEAR(recovered.inclination, classical.inclination, 1e-15);
  EXPECT_NEAR(
    wrap_signed_pi(recovered.right_ascension),
    classical.right_ascension,
    1e-12);
  EXPECT_NEAR(
    wrap_signed_pi(recovered.argument_of_periapsis),
    classical.argument_of_periapsis,
    1e-12);
  EXPECT_NEAR(
    wrap_signed_pi(recovered.mean_anomaly),
    classical.mean_anomaly,
    1e-12);
}

TEST(SatelliteModels, RetrogradeEquinoctialRoundTrip)
{
  const ClassicalElements classical {
    8000.0e3,
    0.2,
    2.5,
    -0.7,
    1.1,
    -0.4,
    3.986004415e14};
  const EquinoctialElements equinoctial {equinoctial_from_classical(classical)};
  EXPECT_EQ(equinoctial.direct_factor, -1);
  const ClassicalElements recovered {classical_from_equinoctial(equinoctial)};
  EXPECT_NEAR(recovered.inclination, 2.5, 1e-12);
  EXPECT_NEAR(wrap_signed_pi(recovered.right_ascension), -0.7, 1e-12);
  EXPECT_NEAR(wrap_signed_pi(recovered.argument_of_periapsis), 1.1, 1e-12);
  EXPECT_NEAR(wrap_signed_pi(recovered.mean_anomaly), -0.4, 1e-12);
}

TEST(SatelliteModels, EquinoctialRejectsAParabola)
{
  const ClassicalElements classical {7000.0e3, 1.0, 0.2, 0.0, 0.0, 0.0, 1.0};
  EXPECT_THROW(equinoctial_from_classical(classical), std::invalid_argument);
}

TEST(SatelliteModels, TerrestrialTimeOffsetAndSiderealCubicSign)
{
  EXPECT_DOUBLE_EQ(terrestrial_minus_atomic_seconds<double>(), 32.184);
  EXPECT_NEAR(tdb_minus_tt_seconds(0.0), 0.0, 1e-15);
  EXPECT_NEAR(
    tdb_minus_tt_seconds(std::numbers::pi / 2.0),
    0.001658,
    1e-15);
  const double at_epoch {greenwich_mean_sidereal_time(0.0)};
  EXPECT_NEAR(
    at_epoch,
    67310.54841 / 86400.0 * 2.0 * std::numbers::pi,
    1e-12);
  const double century {greenwich_mean_sidereal_time(1.0)};
  const double seconds {
    67310.54841
    + (876600.0 * 3600.0 + 8640184.812866)
    + 0.093104
    - 6.2e-6};
  const double wrapped {std::fmod(seconds, 86400.0)};
  EXPECT_NEAR(century, wrapped / 86400.0 * 2.0 * std::numbers::pi, 1e-9);
}

TEST(SatelliteModels, AtmosphereRelativeVelocityCancelsARigidRotation)
{
  const Vector3<double> position {1.0, 0.0, 0.0};
  const Vector3<double> spin {0.0, 0.0, 1.0};
  const Vector3<double> velocity {0.0, 1.0, 0.0};
  const Vector3<double> relative {
    atmosphere_relative_velocity(position, velocity, spin)};
  EXPECT_NEAR(relative.norm(), 0.0, 1e-15);
}

TEST(SatelliteModels, ExponentialAndHarrisPriesterDensities)
{
  EXPECT_NEAR(exponential_density(10.0, 6.0, 2.0, 4.0), 2.0 / std::numbers::e, 1e-15);
  EXPECT_NEAR(harris_priester_density(1.0, 5.0, 1.0, 4), 5.0, 1e-15);
  EXPECT_NEAR(harris_priester_density(1.0, 5.0, -1.0, 4), 1.0, 1e-15);
  EXPECT_NEAR(harris_priester_density(1.0, 5.0, 0.0, 4), 2.0, 1e-15);
}

TEST(SatelliteModels, SolarPressureAndEclipseFraction)
{
  const Vector3<double> toward_sun {1.0, 0.0, 0.0};
  const Vector3<double> acceleration {
    solar_radiation_acceleration(toward_sun, 2.0, 1.0, 1.0, 2.0)};
  EXPECT_NEAR(acceleration.x(), -1.0, 1e-15);
  EXPECT_NEAR(
    inverse_square_pressure(4.0, 1.0, 2.0, 1.0),
    1.0,
    1e-15);
  EXPECT_DOUBLE_EQ(solar_lighting_fraction(0.05, 0.2, 0.1), 0.0);
  EXPECT_DOUBLE_EQ(solar_lighting_fraction(0.5, 0.2, 0.1), 1.0);
  EXPECT_NEAR(solar_lighting_fraction(0.25, 0.20, 0.15), 0.7650988090346171, 1e-12);
}

TEST(SatelliteModels, GibbsRecoversACircularVelocity)
{
  const Vector3<double> first {1.0, 0.0, 0.0};
  const Vector3<double> middle {0.0, 1.0, 0.0};
  const Vector3<double> third {-1.0, 0.0, 0.0};
  const Vector3<double> velocity {gibbs_velocity(first, middle, third, 1.0)};
  EXPECT_NEAR(velocity.x(), -1.0, 1e-12);
  EXPECT_NEAR(velocity.y(), 0.0, 1e-12);
  EXPECT_NEAR(velocity.z(), 0.0, 1e-12);
}

TEST(SatelliteModels, GibbsRecoversAnEllipticVelocity)
{
  const Vector3<double> first {1.2754023536392023, -1.0701896445412893, 0.0};
  const Vector3<double> middle {1.518773737209166, 0.5527884329293759, 0.0};
  const Vector3<double> third {0.32221412209638883, 1.8273670926693302, 0.0};
  const Vector3<double> velocity {gibbs_velocity(first, middle, third, 1.0)};
  EXPECT_NEAR(velocity.x(), -0.24683177727168654, 1e-12);
  EXPECT_NEAR(velocity.y(), 0.8225023017552179, 1e-12);
  EXPECT_NEAR(velocity.z(), 0.0, 1e-12);
}

TEST(SatelliteModels, GibbsRejectsANoncoplanarTriple)
{
  const Vector3<double> first {1.0, 0.0, 0.0};
  const Vector3<double> middle {0.0, 1.0, 0.0};
  const Vector3<double> third {0.0, 0.0, 1.0};
  EXPECT_THROW(gibbs_velocity(first, middle, third, 1.0), std::invalid_argument);
}
