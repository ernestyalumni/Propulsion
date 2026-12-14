#include "Astrodynamics/Sgp4.h"

#include "gtest/gtest.h"

#include <cmath>
#include <string>

using Astrodynamics::Sgp4::GravConst;
using Astrodynamics::Sgp4::GravConstants;
using Astrodynamics::Sgp4::Maneuver;
using Astrodynamics::Sgp4::MeanElements;
using Astrodynamics::Sgp4::OperationMode;
using Astrodynamics::Sgp4::Satellite;
using Astrodynamics::Sgp4::TemeState;
using Astrodynamics::Sgp4::Vector3;
using Astrodynamics::Sgp4::constants_for;
using Astrodynamics::Sgp4::kDegToRad;
using Astrodynamics::Sgp4::kErrorDecayed;
using Astrodynamics::Sgp4::kErrorMeanEccentricity;
using Astrodynamics::Sgp4::kErrorNone;
using Astrodynamics::Sgp4::kManeuverNotSupported;

namespace
{

// pious_squid test/propagator_test.dart, satellite 00005 (Vanguard 1).
// 21600 seconds after the epoch is 360 minutes.
constexpr const char* kLine1 {
  "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"};
constexpr const char* kLine2 {
  "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"};
constexpr double kExpectedXKm {-7154.03120202};
constexpr double kExpectedYKm {-3783.17682504};
constexpr double kExpectedZKm {-3536.19412294};
constexpr double kExpectedVx {4.741887409};
constexpr double kExpectedVy {-4.151817765};
constexpr double kExpectedVz {-2.093935425};

double position_miss(const TemeState& state)
{
  const double dx {state.position_km.x() - kExpectedXKm};
  const double dy {state.position_km.y() - kExpectedYKm};
  const double dz {state.position_km.z() - kExpectedZKm};
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

} // namespace

TEST(Sgp4, WgsConstantsMatchVallado)
{
  const GravConstants wgs72 {constants_for(GravConst::Wgs72)};
  EXPECT_NEAR(wgs72.mu_km3_s2, 398600.8, 1e-9);
  EXPECT_NEAR(wgs72.radius_earth_km, 6378.135, 1e-12);
  EXPECT_NEAR(wgs72.j2, 1.082616e-3, 1e-15);
  EXPECT_NEAR(wgs72.j3, -2.53881e-6, 1e-18);
  EXPECT_NEAR(wgs72.j4, -1.65597e-6, 1e-18);
  const double xke {
    60.0 / std::sqrt(wgs72.radius_earth_km * wgs72.radius_earth_km
      * wgs72.radius_earth_km / wgs72.mu_km3_s2)};
  EXPECT_NEAR(wgs72.xke, xke, 1e-12);

  const GravConstants old {constants_for(GravConst::Wgs72Old)};
  EXPECT_NEAR(old.mu_km3_s2, 398600.79964, 1e-9);
  EXPECT_NEAR(old.xke, 0.0743669161, 1e-16);

  const GravConstants wgs84 {constants_for(GravConst::Wgs84)};
  EXPECT_NEAR(wgs84.mu_km3_s2, 398600.5, 1e-9);
  EXPECT_NEAR(wgs84.radius_earth_km, 6378.137, 1e-12);
  EXPECT_NEAR(wgs84.j2, 0.00108262998905, 1e-17);
  EXPECT_NEAR(wgs84.j3, -0.00000253215306, 1e-17);
  EXPECT_NEAR(wgs84.j4, -0.00000161098761, 1e-17);
}

TEST(Sgp4, VanguardAt360MinutesMatchesPiousSquid)
{
  std::string error {};
  std::optional<Satellite> sat {Satellite::from_tle(kLine1, kLine2, error)};
  ASSERT_TRUE(sat.has_value()) << error;
  EXPECT_EQ(sat->grav_const(), GravConst::Wgs72);
  EXPECT_EQ(sat->operation_mode(), OperationMode::Afspc);
  EXPECT_EQ(sat->satellite_number(), "00005");
  const TemeState state {sat->propagate(360.0)};
  EXPECT_EQ(state.error, kErrorNone);
  EXPECT_LE(position_miss(state), 1e-6);
  EXPECT_NEAR(state.velocity_km_s.x(), kExpectedVx, 1e-6);
  EXPECT_NEAR(state.velocity_km_s.y(), kExpectedVy, 1e-6);
  EXPECT_NEAR(state.velocity_km_s.z(), kExpectedVz, 1e-6);
}

TEST(Sgp4, ParsedElementsMatchTheTle)
{
  std::string error {};
  std::optional<Satellite> from_lines {Satellite::from_tle(kLine1, kLine2, error)};
  ASSERT_TRUE(from_lines.has_value());
  MeanElements elements {};
  elements.satellite_number = std::string {"00005"};
  elements.epoch_year = 0;
  elements.epoch_day = 179.78495062;
  elements.bstar = 0.28098e-4;
  elements.inclination_rad = 34.2682 * kDegToRad;
  elements.raan_rad = 348.7242 * kDegToRad;
  elements.eccentricity = 0.1859667;
  elements.argument_of_perigee_rad = 331.7664 * kDegToRad;
  elements.mean_anomaly_rad = 19.3264 * kDegToRad;
  elements.mean_motion_rev_per_day = 10.82419157;
  elements.ndot_rev_per_day2 = 2.3e-7;
  std::optional<Satellite> from_elements {Satellite::from_elements(elements, error)};
  ASSERT_TRUE(from_elements.has_value()) << error;
  const TemeState a {from_lines->propagate(360.0)};
  const TemeState b {from_elements->propagate(360.0)};
  EXPECT_EQ(a.error, kErrorNone);
  EXPECT_EQ(b.error, kErrorNone);
  const double dx {a.position_km.x() - b.position_km.x()};
  const double dy {a.position_km.y() - b.position_km.y()};
  const double dz {a.position_km.z() - b.position_km.z()};
  EXPECT_LE(std::sqrt(dx * dx + dy * dy + dz * dz), 1e-6);
}

TEST(Sgp4, ManeuverIsRejected)
{
  std::string error {};
  std::optional<Satellite> sat {Satellite::from_tle(kLine1, kLine2, error)};
  ASSERT_TRUE(sat.has_value());
  const TemeState before {sat->propagate(360.0)};
  const Maneuver maneuver {Vector3 {0.1, 0.0, 0.0}, 10.0};
  TemeState ignored {};
  EXPECT_FALSE(sat->propagate_with_maneuver(360.0, maneuver, ignored));
  EXPECT_STREQ(kManeuverNotSupported, "SGP4 cannot apply a maneuver");
  const TemeState after {sat->propagate(360.0)};
  EXPECT_EQ(after.error, kErrorNone);
  EXPECT_NEAR(after.position_km.x(), before.position_km.x(), 1e-9);
}

TEST(Sgp4, EccentricityAtOrAboveOneReturnsCode1)
{
  MeanElements elements {};
  elements.epoch_year = 2000;
  elements.epoch_day = 179.78495062;
  elements.inclination_rad = 0.5;
  elements.raan_rad = 1.0;
  elements.eccentricity = 1.1;
  elements.argument_of_perigee_rad = 0.2;
  elements.mean_anomaly_rad = 0.3;
  elements.mean_motion_rev_per_day = 10.0;
  std::string error {};
  std::optional<Satellite> sat {Satellite::from_elements(elements, error)};
  ASSERT_TRUE(sat.has_value());
  const TemeState state {sat->propagate(0.0)};
  EXPECT_EQ(state.error, kErrorMeanEccentricity);
  EXPECT_DOUBLE_EQ(state.position_km.x(), 0.0);
}

TEST(Sgp4, SubsurfaceOrbitReturnsDecayCode)
{
  MeanElements elements {};
  elements.epoch_year = 2000;
  elements.epoch_day = 1.0;
  elements.inclination_rad = 0.2;
  elements.raan_rad = 0.3;
  elements.eccentricity = 0.001;
  elements.argument_of_perigee_rad = 0.4;
  elements.mean_anomaly_rad = 0.5;
  elements.mean_motion_rev_per_day = 20.0;
  std::string error {};
  std::optional<Satellite> sat {Satellite::from_elements(elements, error)};
  ASSERT_TRUE(sat.has_value());
  const TemeState state {sat->propagate(0.0)};
  EXPECT_EQ(state.error, kErrorDecayed);
  EXPECT_GT(state.position_km.norm(), 0.0);
  EXPECT_LT(state.position_km.norm(), sat->constants().radius_earth_km);
}
