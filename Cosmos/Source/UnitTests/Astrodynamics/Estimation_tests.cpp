#include "Astrodynamics/Covariance.h"
#include "Astrodynamics/Estimation.h"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <numbers>
#include <vector>

using Astrodynamics::Covariance::Frame;
using Astrodynamics::Covariance::StateCovariance;
using Astrodynamics::Covariance::cholesky;
using Astrodynamics::Covariance::covariance_from_sigma_points;
using Astrodynamics::Covariance::from_lower_triangle;
using Astrodynamics::Covariance::from_sigmas;
using Astrodynamics::Covariance::rotate;
using Astrodynamics::Covariance::sigmas;
using Astrodynamics::Covariance::sigma_points;
using Astrodynamics::Estimation::BatchOptions;
using Astrodynamics::Estimation::Cartesian;
using Astrodynamics::Estimation::GaussNewtonOptions;
using Astrodynamics::Estimation::WeightedObservation;
using Astrodynamics::Estimation::batch_least_squares;
using Astrodynamics::Estimation::diagonal_weight;
using Astrodynamics::Estimation::gauss_newton;
using Astrodynamics::Estimation::geocentric_radec;
using Astrodynamics::Estimation::measurement_variance;
using Astrodynamics::Estimation::razel_from_ecef;
using Astrodynamics::Estimation::razel_from_south_east_zenith;
using Astrodynamics::Estimation::topocentric_radec;

namespace
{

std::vector<double> linear_measurement(const std::array<double, 6>& state)
{
  std::vector<double> measurement(6, 0.0);
  for (std::size_t index {0}; index < 6; ++index)
  {
    measurement[index] =
      1.5 * state[index] + 0.25 * state[(index + 2) % 6];
  }
  return measurement;
}

const Cartesian kZero {0.0, 0.0, 0.0};

} // namespace

TEST(Estimation, WeightIsTheInverseOfMeasurementVariance)
{
  const std::vector<double> variance {measurement_variance({2.0})};
  const std::vector<double> weight {diagonal_weight({2.0})};
  EXPECT_NEAR(variance[0], 4.0, 1e-15);
  EXPECT_NEAR(weight[0], 0.25, 1e-15);
  EXPECT_NEAR(variance[0] * weight[0], 1.0, 1e-15);
}

TEST(Estimation, GeocentricAnglesOfTheAxes)
{
  const auto x_axis = geocentric_radec(Cartesian {1.0, 0.0, 0.0}, kZero);
  EXPECT_NEAR(x_axis.right_ascension, 0.0, 1e-15);
  EXPECT_NEAR(x_axis.declination, 0.0, 1e-15);
  const auto y_axis = geocentric_radec(Cartesian {0.0, 1.0, 0.0}, kZero);
  EXPECT_NEAR(y_axis.right_ascension, std::numbers::pi / 2.0, 1e-15);
  EXPECT_NEAR(y_axis.declination, 0.0, 1e-15);
  const auto pole = geocentric_radec(Cartesian {0.0, 0.0, 2.0}, kZero);
  EXPECT_NEAR(pole.declination, std::numbers::pi / 2.0, 1e-15);
}

TEST(Estimation, GeocentricRateOfAUnitCircularMotion)
{
  const auto observation = geocentric_radec(
    Cartesian {1.0, 0.0, 0.0},
    Cartesian {0.0, 1.0, 0.0});
  EXPECT_NEAR(observation.right_ascension_rate, 1.0, 1e-15);
  EXPECT_NEAR(observation.declination_rate, 0.0, 1e-15);
  EXPECT_NEAR(observation.range_rate, 0.0, 1e-15);
}

TEST(Estimation, TopocentricAnglesSubtractTheSite)
{
  const auto observation = topocentric_radec(
    Cartesian {2.0, 0.0, 0.0},
    Cartesian {0.0, 1.0, 0.4},
    Cartesian {1.0, 0.0, 0.0},
    Cartesian {0.0, 0.0, 0.4});
  EXPECT_NEAR(observation.right_ascension, 0.0, 1e-15);
  EXPECT_NEAR(observation.declination, 0.0, 1e-15);
  EXPECT_NEAR(observation.right_ascension_rate, 1.0, 1e-15);
  EXPECT_NEAR(observation.declination_rate, 0.0, 1e-15);
}

TEST(Estimation, RazelOverheadAndDueEast)
{
  const auto overhead = razel_from_ecef(
    Cartesian {2.0, 0.0, 0.0},
    kZero,
    0.0,
    0.0);
  EXPECT_NEAR(overhead.elevation, std::numbers::pi / 2.0, 1e-15);
  EXPECT_NEAR(overhead.range, 2.0, 1e-15);
  const auto east = razel_from_ecef(
    Cartesian {0.0, 3.0, 0.0},
    kZero,
    0.0,
    0.0);
  EXPECT_NEAR(east.azimuth, std::numbers::pi / 2.0, 1e-15);
  EXPECT_NEAR(east.elevation, 0.0, 1e-15);
  const auto sez = razel_from_south_east_zenith(0.0, 3.0, 0.0, 0.0, 0.0, 0.0);
  EXPECT_NEAR(sez.azimuth, std::numbers::pi / 2.0, 1e-15);
  EXPECT_NEAR(sez.elevation, 0.0, 1e-15);
}

TEST(Estimation, BatchRecoversALinearObservationModel)
{
  const std::array<double, 6> truth {1.0, -2.0, 0.5, 0.25, -0.5, 0.125};
  WeightedObservation observation {};
  observation.epoch = 0.0;
  observation.observed = linear_measurement(truth);
  observation.weight = diagonal_weight({1.0, 0.5, 1.0, 2.0, 1.0, 0.5});
  BatchOptions options {};
  options.max_iterations = 25;
  const auto estimate = batch_least_squares(
    std::array<double, 6> {},
    {observation},
    [](const std::array<double, 6>& state, double) { return state; },
    [](const std::array<double, 6>& state, std::size_t) {
      return linear_measurement(state);
    },
    options);
  for (std::size_t index {0}; index < 6; ++index)
  {
    EXPECT_NEAR(estimate.state[index], truth[index], 1e-8);
  }
}

TEST(Estimation, BatchWeightChangesAScalarAverage)
{
  WeightedObservation first {};
  first.epoch = 0.0;
  first.observed = {0.0};
  first.weight = {1.0};
  WeightedObservation second {};
  second.epoch = 1.0;
  second.observed = {3.0};
  second.weight = {3.0};
  BatchOptions options {};
  options.max_iterations = 25;
  const auto estimate = batch_least_squares(
    std::array<double, 6> {},
    {first, second},
    [](const std::array<double, 6>& state, double) { return state; },
    [](const std::array<double, 6>& state, std::size_t) {
      return std::vector<double> {state[0]};
    },
    options);
  EXPECT_NEAR(estimate.state[0], 2.25, 1e-8);
  for (std::size_t index {1}; index < 6; ++index)
  {
    EXPECT_NEAR(estimate.state[index], 0.0, 1e-8);
  }
}

TEST(Estimation, BatchRecoversAStationaryPosition)
{
  const std::array<double, 3> position {4.0, -5.0, 6.0};
  std::vector<WeightedObservation> observations;
  for (const double epoch : {0.0, 10.0, 20.0})
  {
    WeightedObservation observation {};
    observation.epoch = epoch;
    observation.observed = {position[0], position[1], position[2]};
    observation.weight = {1.0, 1.0, 1.0};
    observations.push_back(observation);
  }
  BatchOptions options {};
  options.max_iterations = 25;
  const auto estimate = batch_least_squares(
    std::array<double, 6> {0.5, -1.0, 2.0, 0.0, 0.0, 0.0},
    observations,
    [](const std::array<double, 6>& state, double) { return state; },
    [](const std::array<double, 6>& state, std::size_t) {
      return std::vector<double> {state[0], state[1], state[2]};
    },
    options);
  for (std::size_t index {0}; index < 3; ++index)
  {
    EXPECT_NEAR(estimate.state[index], position[index], 1e-8);
  }
  for (std::size_t index {3}; index < 6; ++index)
  {
    EXPECT_NEAR(estimate.state[index], 0.0, 1e-8);
  }
  for (std::size_t index {0}; index < 3; ++index)
  {
    EXPECT_NEAR(estimate.covariance.matrix[index * 6 + index], 1.0 / 3.0, 1e-8);
  }
}

TEST(Estimation, GaussNewtonRecoversALinearState)
{
  const std::array<double, 6> truth {1.0, -2.0, 0.5, 0.25, -0.75, 1.5};
  const std::vector<double> target {linear_measurement(truth)};
  GaussNewtonOptions options {};
  options.correction_tolerance = 1.0e-12;
  options.max_iterations = 25;
  const auto solved = gauss_newton<6>(
    std::array<double, 6> {},
    [&target](const std::array<double, 6>& state) {
      const std::vector<double> predicted {linear_measurement(state)};
      std::vector<double> residual(6, 0.0);
      for (std::size_t index {0}; index < 6; ++index)
      {
        residual[index] = predicted[index] - target[index];
      }
      return residual;
    },
    options);
  for (std::size_t index {0}; index < 6; ++index)
  {
    EXPECT_NEAR(solved.parameters[index], truth[index], 1e-8);
  }
}

TEST(Estimation, GaussNewtonCanCorrectTwoForceScalars)
{
  const std::array<double, 6> truth_state {0.5, -0.25, 0.125, 0.0, 0.1, -0.1};
  const double inverse_ballistic {0.3};
  const double inverse_area_to_mass {-0.2};
  const std::vector<double> target {linear_measurement(truth_state)};
  GaussNewtonOptions options {};
  options.correction_tolerance = 1.0e-12;
  options.max_iterations = 25;
  const auto solved = gauss_newton<8>(
    std::array<double, 8> {},
    [&](const std::array<double, 8>& parameters) {
      std::array<double, 6> state {};
      for (std::size_t index {0}; index < 6; ++index)
      {
        state[index] = parameters[index];
      }
      std::vector<double> residual {linear_measurement(state)};
      for (std::size_t index {0}; index < 6; ++index)
      {
        residual[index] -= target[index];
      }
      residual.push_back(parameters[6] - inverse_ballistic);
      residual.push_back(parameters[7] - inverse_area_to_mass);
      return residual;
    },
    options);
  for (std::size_t index {0}; index < 6; ++index)
  {
    EXPECT_NEAR(solved.parameters[index], truth_state[index], 1e-8);
  }
  EXPECT_NEAR(solved.parameters[6], inverse_ballistic, 1e-8);
  EXPECT_NEAR(solved.parameters[7], inverse_area_to_mass, 1e-8);
}

TEST(Covariance, SigmasRoundTripAndZeroVariancesAreFloored)
{
  const StateCovariance covariance {from_sigmas(
    {1.0, 2.0, 3.0, 0.0, 0.0, 0.0},
    Frame::inertial)};
  const auto recovered {sigmas(covariance)};
  EXPECT_NEAR(recovered[0], 1.0, 1e-15);
  EXPECT_NEAR(recovered[1], 2.0, 1e-15);
  EXPECT_NEAR(recovered[2], 3.0, 1e-15);
  EXPECT_NEAR(covariance.matrix[0], 1.0, 1e-15);
  EXPECT_NEAR(covariance.matrix[7], 4.0, 1e-15);
  EXPECT_NEAR(covariance.matrix[14], 9.0, 1e-15);
  const double floor {Astrodynamics::Covariance::machine_epsilon()};
  for (std::size_t index {3}; index < 6; ++index)
  {
    EXPECT_NEAR(covariance.matrix[index * 6 + index], floor, floor * 1e-12);
    EXPECT_NEAR(recovered[index], std::sqrt(floor), 1e-12);
  }
  EXPECT_EQ(covariance.frame, Frame::inertial);
}

TEST(Covariance, LowerTriangleIsSymmetrized)
{
  std::array<double, 21> values {};
  std::size_t index {0};
  for (std::size_t row {0}; row < 6; ++row)
  {
    for (std::size_t column {0}; column <= row; ++column)
    {
      values[index] = static_cast<double>(row + 1) * 0.1
        + static_cast<double>(column) * 0.01;
      ++index;
    }
  }
  const StateCovariance covariance {from_lower_triangle(values, Frame::ric)};
  EXPECT_EQ(covariance.frame, Frame::ric);
  EXPECT_NEAR(covariance.matrix[6], values[1], 1e-15);
  EXPECT_NEAR(covariance.matrix[1], values[1], 1e-15);
  EXPECT_NEAR(covariance.matrix[14], values[5], 1e-15);
}

TEST(Covariance, AQuarterTurnMovesXVarianceOntoY)
{
  const StateCovariance covariance {from_sigmas(
    {2.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    Frame::inertial)};
  const std::array<double, 9> quarter_turn {
    0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0};
  const StateCovariance turned {rotate(covariance, quarter_turn, Frame::ric)};
  EXPECT_EQ(turned.frame, Frame::ric);
  EXPECT_NEAR(turned.matrix[7], 4.0, 1e-12);
  EXPECT_LT(turned.matrix[0], 1e-12);
  EXPECT_NEAR(turned.matrix[1], 0.0, 1e-12);
}

TEST(Covariance, EquinoctialIsNotRelabeledEarthFixed)
{
  const StateCovariance covariance {from_sigmas(
    {1.0, 1.0, 1.0, 1.0, 1.0, 1.0},
    Frame::equinoctial)};
  EXPECT_EQ(covariance.frame, Frame::equinoctial);
  EXPECT_NE(covariance.frame, Frame::earth_fixed);
  const auto points {sigma_points(covariance)};
  EXPECT_EQ(points.size(), 12U);
  EXPECT_EQ(covariance.frame, Frame::equinoctial);
}

TEST(Covariance, DiagonalCholeskySigmaPointsSitOnTheAxes)
{
  const StateCovariance covariance {from_sigmas(
    {2.0, 2.0, 2.0, 2.0, 2.0, 2.0},
    Frame::inertial)};
  const auto points {sigma_points(covariance)};
  const double expected {2.0 * std::sqrt(6.0)};
  EXPECT_NEAR(points[0][0], expected, 1e-12);
  for (std::size_t index {1}; index < 6; ++index)
  {
    EXPECT_NEAR(points[0][index], 0.0, 1e-12);
  }
  EXPECT_NEAR(points[1][0], -expected, 1e-12);
  const StateCovariance rebuilt {
    covariance_from_sigma_points(points, Frame::inertial)};
  for (std::size_t index {0}; index < 6; ++index)
  {
    EXPECT_NEAR(rebuilt.matrix[index * 6 + index], 4.0, 1e-12);
  }
  EXPECT_EQ(rebuilt.frame, Frame::inertial);
}

TEST(Covariance, ANonPositiveDefiniteMatrixIsRejected)
{
  std::array<double, 21> values {};
  std::size_t index {0};
  for (std::size_t row {0}; row < 6; ++row)
  {
    for (std::size_t column {0}; column <= row; ++column)
    {
      if (row == column)
      {
        values[index] = 1.0;
      }
      ++index;
    }
  }
  values[1] = 2.0;
  const StateCovariance covariance {from_lower_triangle(values, Frame::earth_fixed)};
  EXPECT_THROW(cholesky(covariance), std::invalid_argument);
  EXPECT_THROW(sigma_points(covariance), std::invalid_argument);
}
