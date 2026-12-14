#include "Algebra/Modules/Vectors/Vector3.h"
#include "Astrodynamics/Geopotential.h"
#include "Astrodynamics/TwoBodyAcceleration.h"

#include "gtest/gtest.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Algebra::Modules::Vectors::Vector3;
using Astrodynamics::Geopotential::NormalizedStokes;
using Astrodynamics::Geopotential::acceleration;
using Astrodynamics::Geopotential::parse_normalized_stokes;
using Astrodynamics::TwoBodyAcceleration::AccelerationInputs;
using Astrodynamics::TwoBodyAcceleration::J2Perturbation;

namespace
{

constexpr double kMuM3S2 {3.986004415e14};
constexpr double kEgm96RadiusM {6378136.3};
constexpr double kCbar20 {-4.84165371736e-4};

std::vector<NormalizedStokes> load_egm96()
{
  const std::filesystem::path csv {
    std::filesystem::path(__FILE__)
      .parent_path()
      .parent_path()
      .parent_path()
      / "Astrodynamics" / "data" / "egm96_normalized.csv"};
  std::ifstream input {csv};
  if (!input.is_open())
  {
    throw std::runtime_error("could not open " + csv.string());
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return parse_normalized_stokes(buffer.str());
}

std::vector<NormalizedStokes> cbar_20_only()
{
  return {NormalizedStokes{2, 0, kCbar20, 0.0}};
}

double relative_error(
  const Vector3<double>& got,
  const Vector3<double>& expected)
{
  return (got - expected).norm() / expected.norm();
}

Vector3<double> aspherical(
  const Vector3<double>& position,
  int degree,
  int order,
  const std::vector<NormalizedStokes>& table)
{
  const Vector3<double> full {acceleration<double>(
    kMuM3S2, kEgm96RadiusM, degree, order, table, position)};
  const Vector3<double> point {acceleration<double>(
    kMuM3S2, kEgm96RadiusM, 0, 0, table, position)};
  return full - point;
}

Vector3<double> j2_reference(const Vector3<double>& position, double j2)
{
  const J2Perturbation<double> perturbation {kMuM3S2, j2, kEgm96RadiusM};
  return perturbation(AccelerationInputs<double>{position});
}

} // namespace

namespace GoogleUnitTests
{
namespace Astrodynamics
{
namespace Geopotential
{

//------------------------------------------------------------------------------
/// Shared EGM96 table: 2553 normalized rows, degree and order 2 through 70.
//------------------------------------------------------------------------------
TEST(GeopotentialTests, Egm96TableHas2553RowsAndThePublishedCbar20)
{
  const std::vector<NormalizedStokes> table {load_egm96()};
  ASSERT_EQ(table.size(), 2553U);
  EXPECT_EQ(table.front().degree, 2);
  EXPECT_EQ(table.front().order, 0);
  EXPECT_NEAR(table.front().c_bar, kCbar20, 1.0e-18);
  EXPECT_DOUBLE_EQ(table.front().s_bar, 0.0);
  EXPECT_EQ(table.back().degree, 70);
  EXPECT_EQ(table.back().order, 70);
  const double j2 {-std::sqrt(5.0) * table.front().c_bar};
  EXPECT_NEAR(j2, 1.0826266835531513e-3, 1.0e-18);
}

//------------------------------------------------------------------------------
/// Degree 0 and 1 are the point mass, in m/s^2 for meter inputs.
//------------------------------------------------------------------------------
TEST(GeopotentialTests, Degree0AndDegree1ReturnThePointMassAccelerationInMeters)
{
  const std::vector<NormalizedStokes> table {load_egm96()};
  const Vector3<double> position {3.0e6, -4.0e6, 5.0e6};
  const double radius {position.norm()};
  const Vector3<double> expected {
    position * (-kMuM3S2 / (radius * radius * radius))};
  for (const int degree : {0, 1, -4})
  {
    const Vector3<double> got {acceleration<double>(
      kMuM3S2, kEgm96RadiusM, degree, 70, table, position)};
    EXPECT_LT(relative_error(got, expected), 1.0e-15);
  }
  EXPECT_THROW(
    acceleration<double>(
      kMuM3S2,
      kEgm96RadiusM,
      2,
      0,
      table,
      Vector3<double>{0.0, 0.0, 0.0}),
    std::invalid_argument);
}

//------------------------------------------------------------------------------
/// Degree 2 order 0 matches J2Perturbation to relative 1e-10, in m and s.
/// The vector is neither equatorial nor polar. Cbar_20 is not sign-flipped:
/// J2 = -sqrt(5) Cbar_20.
//------------------------------------------------------------------------------
TEST(GeopotentialTests, Degree2Order0MatchesJ2ToRelative1e10InMeters)
{
  const double j2 {-std::sqrt(5.0) * kCbar20};
  const std::vector<NormalizedStokes> table {load_egm96()};
  const std::vector<NormalizedStokes> only_c20 {cbar_20_only()};
  const Vector3<double> position {3.0e6, -4.0e6, 5.0e6};
  const Vector3<double> expected {j2_reference(position, j2)};
  const Vector3<double> from_file {aspherical(position, 2, 0, table)};
  const Vector3<double> from_c20 {aspherical(position, 2, 0, only_c20)};
  EXPECT_LT(relative_error(from_c20, expected), 1.0e-10);
  EXPECT_LT(relative_error(from_file, expected), 1.0e-10);
  const Vector3<double> with_sectoral {aspherical(position, 2, 2, table)};
  EXPECT_GT(
    (with_sectoral - from_file).norm() / expected.norm(),
    1.0e-6);
}

//------------------------------------------------------------------------------
/// Equator and 45 degrees latitude, degree 2 order 0, in meters.
//------------------------------------------------------------------------------
TEST(GeopotentialTests, EquatorAndLatitude45DegreesMatchJ2InMeters)
{
  const double j2 {-std::sqrt(5.0) * kCbar20};
  const std::vector<NormalizedStokes> table {cbar_20_only()};
  const Vector3<double> equator {7.0e6, 0.0, 0.0};
  const Vector3<double> equator_xy {5.0e6, 5.0e6, 0.0};
  constexpr double kLatitude {0.7853981633974483}; // pi/4
  constexpr double kLongitude {0.3490658503988659}; // 20 degrees
  constexpr double kRadius {7.2e6};
  const Vector3<double> at_45 {
    kRadius * std::cos(kLatitude) * std::cos(kLongitude),
    kRadius * std::cos(kLatitude) * std::sin(kLongitude),
    kRadius * std::sin(kLatitude)};
  for (const Vector3<double>& position : {equator, equator_xy, at_45})
  {
    EXPECT_LT(
      relative_error(aspherical(position, 2, 0, table), j2_reference(position, j2)),
      1.0e-10);
  }
}

//------------------------------------------------------------------------------
/// The Pines recurrence was evaluated on the polar axis. It matches J2.
//------------------------------------------------------------------------------
TEST(GeopotentialTests, ComputedPolarAxisDegree2Order0MatchesJ2InMeters)
{
  const double j2 {-std::sqrt(5.0) * kCbar20};
  const Vector3<double> position {0.0, 0.0, 7.0e6};
  const Vector3<double> got {aspherical(position, 2, 0, cbar_20_only())};
  EXPECT_LT(relative_error(got, j2_reference(position, j2)), 1.0e-10);
  EXPECT_NEAR(got.x(), 0.0, 1.0e-18);
  EXPECT_NEAR(got.y(), 0.0, 1.0e-18);
  EXPECT_GT(got.z(), 0.0);
}

//------------------------------------------------------------------------------
/// Degree 4 and 70 at the equator and at 45 degrees, in m/s^2.
/// The references agree with the classical spherical gradient to ~1e-15.
//------------------------------------------------------------------------------
TEST(GeopotentialTests, Degree4AndDegree70MatchTheReferenceFieldInMeters)
{
  const std::vector<NormalizedStokes> table {load_egm96()};
  const Vector3<double> equator {7.0e6, 0.0, 0.0};
  const Vector3<double> at_45 {
    4784133.775598459, 1741282.291065422, 5091168.824543142};
  const Vector3<double> equator_degree_4 {
    -8.1457109542497719, 1.8417318135491953e-5, 6.1393105992607405e-5};
  const Vector3<double> latitude_degree_4 {
    -5.0993908181626209, -1.8561295753617504, -5.4405399789343516};
  const Vector3<double> equator_degree_70 {
    -8.1457457422285682, -2.1912824196485010e-5, 3.0102346410041047e-5};
  const Vector3<double> latitude_degree_70 {
    -5.0993863358457938, -1.8560963429393444, -5.4405222284832417};

  EXPECT_LT(
    relative_error(
      acceleration<double>(kMuM3S2, kEgm96RadiusM, 4, 4, table, equator),
      equator_degree_4),
    1.0e-12);
  EXPECT_LT(
    relative_error(
      acceleration<double>(kMuM3S2, kEgm96RadiusM, 4, 4, table, at_45),
      latitude_degree_4),
    1.0e-12);
  EXPECT_LT(
    relative_error(
      acceleration<double>(kMuM3S2, kEgm96RadiusM, 70, 70, table, equator),
      equator_degree_70),
    1.0e-12);
  EXPECT_LT(
    relative_error(
      acceleration<double>(kMuM3S2, kEgm96RadiusM, 70, 70, table, at_45),
      latitude_degree_70),
    1.0e-12);

  const Vector3<double> clamped {acceleration<double>(
    kMuM3S2, kEgm96RadiusM, 90, 90, table, equator)};
  const Vector3<double> capped {acceleration<double>(
    kMuM3S2, kEgm96RadiusM, 70, 70, table, equator)};
  EXPECT_DOUBLE_EQ(clamped.x(), capped.x());
  EXPECT_DOUBLE_EQ(clamped.y(), capped.y());
  EXPECT_DOUBLE_EQ(clamped.z(), capped.z());
}

} // namespace Geopotential
} // namespace Astrodynamics
} // namespace GoogleUnitTests
