#include "Astrodynamics/Frames.h"

#include "gtest/gtest.h"

#include <cmath>
#include <numbers>

using Algebra::Modules::Vectors::Vector3;
using Astrodynamics::Frames::CartesianState;
using Astrodynamics::Frames::EarthOrientation;
using Astrodynamics::Frames::GeodeticPosition;
using Astrodynamics::Frames::NutationAngles;
using Astrodynamics::Frames::apply_nutation;
using Astrodynamics::Frames::apply_polar_motion;
using Astrodynamics::Frames::apply_precession;
using Astrodynamics::Frames::earth_rotation_rate;
using Astrodynamics::Frames::egm96_equatorial_radius_meters;
using Astrodynamics::Frames::egm96_flattening;
using Astrodynamics::Frames::gcrf_to_j2000;
using Astrodynamics::Frames::geodetic_to_rectangular;
using Astrodynamics::Frames::greenwich_mean_sidereal_angle;
using Astrodynamics::Frames::iau1980_four_term_count;
using Astrodynamics::Frames::iau1980_term_count;
using Astrodynamics::Frames::itrf_to_j2000;
using Astrodynamics::Frames::j2000_to_gcrf;
using Astrodynamics::Frames::j2000_to_itrf;
using Astrodynamics::Frames::j2000_to_teme;
using Astrodynamics::Frames::nutation_angles;
using Astrodynamics::Frames::precession_angles;
using Astrodynamics::Frames::pseudo_earth_fixed_to_tod;
using Astrodynamics::Frames::rectangular_to_geodetic;
using Astrodynamics::Frames::rotate_z;
using Astrodynamics::Frames::teme_to_j2000;
using Astrodynamics::Frames::tod_to_pseudo_earth_fixed;
using Astrodynamics::SatelliteModels::earth_rotation_rate_iau_1980;
using Astrodynamics::SatelliteModels::earth_rotation_rate_iers;
using Astrodynamics::SatelliteModels::greenwich_mean_sidereal_time;

namespace
{

void expect_near_vector(
  const Vector3<double>& actual,
  const Vector3<double>& expected,
  const double tolerance)
{
  EXPECT_NEAR(actual.x(), expected.x(), tolerance);
  EXPECT_NEAR(actual.y(), expected.y(), tolerance);
  EXPECT_NEAR(actual.z(), expected.z(), tolerance);
}

struct Matrix
{
  double rows[3][3];

  Vector3<double> apply(const Vector3<double>& vector) const
  {
    const auto row = [&](const int index) {
      return rows[index][0] * vector.x()
        + rows[index][1] * vector.y()
        + rows[index][2] * vector.z();
    };
    return Vector3<double>{row(0), row(1), row(2)};
  }

  Matrix mul(const Matrix& right) const
  {
    Matrix product {};
    for (int i {0}; i < 3; ++i)
    {
      for (int j {0}; j < 3; ++j)
      {
        product.rows[i][j] = rows[i][0] * right.rows[0][j]
          + rows[i][1] * right.rows[1][j]
          + rows[i][2] * right.rows[2][j];
      }
    }
    return product;
  }
};

Matrix rotation_x(const double angle)
{
  const double cosine {std::cos(angle)};
  const double sine {std::sin(angle)};
  return Matrix{{
    {1.0, 0.0, 0.0},
    {0.0, cosine, sine},
    {0.0, -sine, cosine}}};
}

Matrix rotation_z(const double angle)
{
  const double cosine {std::cos(angle)};
  const double sine {std::sin(angle)};
  return Matrix{{
    {cosine, sine, 0.0},
    {-sine, cosine, 0.0},
    {0.0, 0.0, 1.0}}};
}

Matrix nutation_matrix(const NutationAngles<double>& angles)
{
  return rotation_x(-angles.obliquity)
    .mul(rotation_z(-angles.delta_psi))
    .mul(rotation_x(angles.mean_obliquity));
}

CartesianState<double> sample_state()
{
  return CartesianState<double>{
    Vector3<double>{7000000.0, -1400000.0, 2200000.0},
    Vector3<double>{-100.0, 7500.0, 200.0}};
}

EarthOrientation<double> quarter_century()
{
  EarthOrientation<double> orientation {};
  orientation.julian_centuries_tt = 0.2;
  orientation.julian_centuries_ut1 = 0.0;
  orientation.length_of_day_seconds = 0.0015;
  orientation.polar_motion_x = 1.2e-6;
  orientation.polar_motion_y = -0.8e-6;
  return orientation;
}

Vector3<double> cross(const Vector3<double>& left, const Vector3<double>& right)
{
  return Vector3<double>{
    left.y() * right.z() - left.z() * right.y(),
    left.z() * right.x() - left.x() * right.z(),
    left.x() * right.y() - left.y() * right.x()};
}

} // namespace

TEST(Frames, Rotation3RoundTripIsIdentity)
{
  const Vector3<double> vector {0.3, -0.8, 0.5};
  const Vector3<double> restored {rotate_z(rotate_z(vector, 1.2), -1.2)};
  expect_near_vector(restored, vector, 1e-15);
}

TEST(Frames, GreenwichSiderealTimeAtEpochMatchesTheExistingFunction)
{
  const double from_frames {greenwich_mean_sidereal_angle(0.0)};
  const double from_models {greenwich_mean_sidereal_time(0.0)};
  const double epoch_constant {67310.54841 / 86400.0 * 2.0 * std::numbers::pi};
  EXPECT_NEAR(from_frames, from_models, 1e-15);
  EXPECT_NEAR(from_models, epoch_constant, 1e-12);
  EXPECT_NEAR(greenwich_mean_sidereal_angle(0.2), greenwich_mean_sidereal_time(0.2), 1e-15);
}

TEST(Frames, GeodeticRoundTripAtMidLatitude)
{
  const GeodeticPosition<double> geodetic {0.6, -1.2, 500e3};
  const Vector3<double> rectangular {geodetic_to_rectangular(
    geodetic,
    egm96_equatorial_radius_meters(),
    egm96_flattening())};
  expect_near_vector(
    rectangular,
    Vector3<double>{2059060.7902958547, -5296216.551816182, 3863402.5703975027},
    1e-6);
  const GeodeticPosition<double> recovered {rectangular_to_geodetic(
    rectangular,
    egm96_equatorial_radius_meters(),
    egm96_flattening())};
  EXPECT_NEAR(recovered.latitude, 0.6, 1e-12);
  EXPECT_NEAR(recovered.longitude, -1.2, 1e-12);
  EXPECT_NEAR(recovered.height, 500e3, 1e-6);
}

TEST(Frames, ZeroNutationLeavesPrecessionAlone)
{
  const auto precession {precession_angles(0.4)};
  const auto zero {nutation_angles(0.4, 0, 0.0, 0.0)};
  EXPECT_DOUBLE_EQ(zero.delta_psi, 0.0);
  EXPECT_DOUBLE_EQ(zero.delta_epsilon, 0.0);
  EXPECT_NEAR(zero.obliquity, zero.mean_obliquity, 1e-18);
  const Vector3<double> sample {1.0e6, -2.0e6, 3.5e6};
  const Vector3<double> precessed {apply_precession(sample, precession)};
  expect_near_vector(apply_nutation(precessed, zero), precessed, 1e-9);
}

TEST(Frames, SingleTermNutationMatchesAnIndependentMatrix)
{
  const double node {125.04452222 * std::numbers::pi / 180.0};
  const double scale {std::numbers::pi / (180.0 * 3600.0 * 10000.0)};
  const double delta_psi {-171996.0 * std::sin(node) * scale};
  const double delta_epsilon {92025.0 * std::cos(node) * scale};
  const double mean {23.439291 * std::numbers::pi / 180.0};
  const auto angles {nutation_angles(0.0, 1, 0.0, 0.0)};
  EXPECT_NEAR(angles.delta_psi, delta_psi, 1e-18);
  EXPECT_NEAR(angles.delta_epsilon, delta_epsilon, 1e-18);
  EXPECT_NEAR(angles.mean_obliquity, mean, 1e-15);
  EXPECT_NEAR(angles.obliquity, mean + delta_epsilon, 1e-18);
  EXPECT_NEAR(angles.equation_of_equinoxes, delta_psi * std::cos(angles.obliquity), 1e-18);

  const auto later {nutation_angles(0.2, 1, 0.0, 0.0)};
  const Vector3<double> vector {6.0e6, -2.0e6, 3.0e6};
  expect_near_vector(apply_nutation(vector, later), nutation_matrix(later).apply(vector), 1e-8);
}

TEST(Frames, PolarMotionOfZeroAnglesLeavesAVectorUnchanged)
{
  const Vector3<double> around_z {0.2, -0.5, 0.8};
  expect_near_vector(apply_polar_motion(around_z, 0.0, 0.0), around_z, 1e-15);
  const Vector3<double> pole {0.0, 0.0, 1.0};
  expect_near_vector(apply_polar_motion(pole, 0.0, 0.0), pole, 1e-15);
}

TEST(Frames, FixedParticleHasInertialVelocityOmegaCrossR)
{
  const double theta {0.7};
  const double omega {earth_rotation_rate_iers()};
  const Vector3<double> inertial_position {7.0e6, -1.2e6, 3.4e6};
  const Vector3<double> inertial_velocity {
    -omega * inertial_position.y(),
    omega * inertial_position.x(),
    0.0};
  const CartesianState<double> fixed {tod_to_pseudo_earth_fixed(
    CartesianState<double>{inertial_position, inertial_velocity},
    theta,
    omega)};
  EXPECT_LT(fixed.velocity.norm(), 1e-7);
  const Vector3<double> rotating_position {rotate_z(inertial_position, theta)};
  const Vector3<double> transported {
    rotate_z(inertial_velocity, theta)
    - cross(Vector3<double>{0.0, 0.0, omega}, rotating_position)};
  expect_near_vector(fixed.velocity, transported, 1e-7);
  const CartesianState<double> recovered {pseudo_earth_fixed_to_tod(
    CartesianState<double>{rotating_position, Vector3<double>{}},
    theta,
    omega)};
  expect_near_vector(recovered.velocity, inertial_velocity, 1e-7);
  expect_near_vector(recovered.position, inertial_position, 1e-6);
}

TEST(Frames, FourAndFullNutationSeriesAreAvailable)
{
  const auto four {nutation_angles(0.0, iau1980_four_term_count, 0.0, 0.0)};
  const auto full {nutation_angles(0.0, iau1980_term_count, 0.0, 0.0)};
  EXPECT_NEAR(four.delta_psi, -6.799710358613798e-5, 1e-16);
  EXPECT_NEAR(four.delta_epsilon, -2.7958578302496743e-5, 1e-16);
  EXPECT_NEAR(full.delta_psi, -6.750247617818146e-5, 1e-16);
  EXPECT_NEAR(full.delta_epsilon, -2.7992212382481992e-5, 1e-16);
  EXPECT_GT(std::abs(four.delta_psi - full.delta_psi), 1e-8);
  const auto quarter {precession_angles(0.25)};
  EXPECT_NEAR(quarter.zeta, 0.0027953080518643577, 1e-15);
  EXPECT_NEAR(quarter.theta, 0.002429160916255089, 1e-15);
  EXPECT_NEAR(quarter.z, 0.0027955482925725353, 1e-15);
}

TEST(Frames, NutationTermCountOutsideTheSeriesIsRejected)
{
  EXPECT_THROW(nutation_angles(0.0, 107, 0.0, 0.0), std::invalid_argument);
  EXPECT_THROW(nutation_angles(0.0, -1, 0.0, 0.0), std::invalid_argument);
}

TEST(Frames, GeodeticPoleIsRejected)
{
  const Vector3<double> pole {0.0, 0.0, egm96_equatorial_radius_meters()};
  EXPECT_THROW(
    rectangular_to_geodetic(pole, egm96_equatorial_radius_meters(), egm96_flattening()),
    std::invalid_argument);
}

TEST(Frames, GcrfMatchesJ2000WhenCorrectionsVanish)
{
  EarthOrientation<double> orientation {quarter_century()};
  orientation.delta_psi_correction = 0.0;
  orientation.delta_epsilon_correction = 0.0;
  const CartesianState<double> state {sample_state()};
  const CartesianState<double> gcrf {j2000_to_gcrf(state, orientation)};
  expect_near_vector(gcrf.position, state.position, 1e-6);
  expect_near_vector(gcrf.velocity, state.velocity, 1e-9);
  orientation.delta_psi_correction = 1.5e-8;
  orientation.delta_epsilon_correction = -2.0e-8;
  const CartesianState<double> corrected {j2000_to_gcrf(state, orientation)};
  expect_near_vector(
    corrected.position,
    Vector3<double>{6999999.993610682, -1400000.1406044813, 2199999.930854061},
    1e-4);
  expect_near_vector(
    corrected.velocity,
    Vector3<double>{-99.99989531889975, 7499.999997380128, 200.00015058561735},
    1e-7);
  const CartesianState<double> back {gcrf_to_j2000(corrected, orientation)};
  expect_near_vector(back.position, state.position, 1e-5);
  expect_near_vector(back.velocity, state.velocity, 1e-8);
}

TEST(Frames, EarthFixedChainMatchesAnIndependentReduction)
{
  const EarthOrientation<double> orientation {quarter_century()};
  const CartesianState<double> state {sample_state()};
  const CartesianState<double> itrf {j2000_to_itrf(state, orientation)};
  expect_near_vector(
    itrf.position,
    Vector3<double>{2617200.4074061518, 6637106.89684252, 2213385.205371746},
    1e-4);
  expect_near_vector(
    itrf.velocity,
    Vector3<double>{-6915.166561825506, 1039.0540516172082, 199.7229987972804},
    1e-6);
  const CartesianState<double> back {itrf_to_j2000(itrf, orientation)};
  expect_near_vector(back.position, state.position, 1e-4);
  expect_near_vector(back.velocity, state.velocity, 1e-7);
}

TEST(Frames, TemeRotatesVelocityWithoutTheTransportTerm)
{
  EarthOrientation<double> orientation {};
  orientation.julian_centuries_tt = 0.2;
  orientation.nutation_terms = iau1980_four_term_count;
  const CartesianState<double> state {sample_state()};
  const CartesianState<double> teme {j2000_to_teme(state, orientation)};
  expect_near_vector(
    teme.position,
    Vector3<double>{7001973.6567586325, -1368669.4485664705, 2213393.0628378936},
    1e-4);
  expect_near_vector(
    teme.velocity,
    Vector3<double>{-133.92558976836887, 7499.478472799723, 199.71622973288095},
    1e-6);
  EXPECT_NEAR(teme.velocity.norm(), state.velocity.norm(), 1e-7);
  const CartesianState<double> back {teme_to_j2000(teme, orientation)};
  expect_near_vector(back.position, state.position, 1e-4);
  expect_near_vector(back.velocity, state.velocity, 1e-7);
}

TEST(Frames, OlderIauRotationRateRemainsAvailable)
{
  const double iau {earth_rotation_rate(0.0, earth_rotation_rate_iau_1980())};
  const double iers {earth_rotation_rate(0.0, earth_rotation_rate_iers())};
  EXPECT_NEAR(iau, earth_rotation_rate_iau_1980(), 1e-20);
  EXPECT_GT(std::abs(iers - iau), 1e-12);
  EXPECT_NEAR(earth_rotation_rate(864.0, earth_rotation_rate_iers()), iers * 0.99, 1e-16);
}
