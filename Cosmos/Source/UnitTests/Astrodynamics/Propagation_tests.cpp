#include "Astrodynamics/Propagation.h"

#include "gtest/gtest.h"

#include <cmath>
#include <numbers>

using Astrodynamics::Propagation::CartesianState;
using Astrodynamics::Propagation::KeplerOrbit;
using Astrodynamics::Propagation::Rk89Settings;
using Astrodynamics::Propagation::State6;
using Astrodynamics::Propagation::default_rk89_settings;
using Astrodynamics::Propagation::eccentric_anomaly;
using Astrodynamics::Propagation::kepler_state;
using Astrodynamics::Propagation::propagate_kepler;
using Astrodynamics::Propagation::rk89_first_node;
using Astrodynamics::Propagation::rk89_nodes;
using Astrodynamics::Propagation::rk89_propagate;
using Astrodynamics::Propagation::rk89_step;

namespace
{

double state_separation(
  const CartesianState& left,
  const CartesianState& right)
{
  const auto dr = left.position - right.position;
  const auto dv = left.velocity - right.velocity;
  return std::hypot(dr.norm(), dv.norm());
}

double array_norm(const State6& state)
{
  double total {0.0};
  for (const double value : state)
  {
    total += value * value;
  }
  return std::sqrt(total);
}

KeplerOrbit unit_circle()
{
  return KeplerOrbit {1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
}

} // namespace

namespace GoogleUnitTests
{
namespace Astrodynamics
{
namespace Propagation
{

//------------------------------------------------------------------------------
/// A unit circular orbit returns to its initial state after one period.
//------------------------------------------------------------------------------
TEST(KeplerPropagationTests, CircularOrbitClosesAfterOnePeriod)
{
  const KeplerOrbit orbit {unit_circle()};
  const CartesianState start {kepler_state(orbit)};
  EXPECT_NEAR(start.position.x(), 1.0, 1.0e-15);
  EXPECT_NEAR(start.position.y(), 0.0, 1.0e-15);
  EXPECT_NEAR(start.position.z(), 0.0, 1.0e-15);
  EXPECT_NEAR(start.velocity.x(), 0.0, 1.0e-15);
  EXPECT_NEAR(start.velocity.y(), 1.0, 1.0e-15);
  EXPECT_NEAR(start.velocity.z(), 0.0, 1.0e-15);
  const CartesianState end {
    propagate_kepler(orbit, 2.0 * std::numbers::pi)};
  EXPECT_LT(state_separation(start, end), 1.0e-10);
}

//------------------------------------------------------------------------------
/// Newton residual of Kepler's equation at M = 0.5, e = 0.1.
//------------------------------------------------------------------------------
TEST(KeplerPropagationTests, EccentricAnomalyResidual)
{
  constexpr double mean_anomaly {0.5};
  constexpr double eccentricity {0.1};
  const double eccentric {eccentric_anomaly(mean_anomaly, eccentricity)};
  const double residual {std::abs(
    eccentric - eccentricity * std::sin(eccentric) - mean_anomaly)};
  EXPECT_LT(residual, 1.0e-12);
}

TEST(RungeKutta89Tests, FirstNodeIsTheDartAbscissa)
{
  EXPECT_DOUBLE_EQ(rk89_nodes[1], rk89_first_node);
  EXPECT_DOUBLE_EQ(rk89_first_node, 0.03462);
}

//------------------------------------------------------------------------------
/// Harmonic oscillator over one period, tolerance 1e-9.
//------------------------------------------------------------------------------
TEST(RungeKutta89Tests, HarmonicOscillatorClosesOnePeriod)
{
  const State6 start {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  Rk89Settings settings {default_rk89_settings()};
  settings.tolerance = 1.0e-9;
  const State6 end {rk89_propagate(
    0.0,
    start,
    2.0 * std::numbers::pi,
    settings,
    [](const double, const State6& state)
    {
      return State6 {
        state[3],
        state[4],
        state[5],
        -state[0],
        -state[1],
        -state[2]};
    })};
  State6 difference {};
  for (std::size_t index {0}; index < difference.size(); ++index)
  {
    difference[index] = end[index] - start[index];
  }
  EXPECT_LT(array_norm(difference), 1.0e-6);
}

//------------------------------------------------------------------------------
/// One fixed step of y' = y, h = 0.2, against exp(h). Tolerance 1e-12.
//------------------------------------------------------------------------------
TEST(RungeKutta89Tests, FixedStepMatchesTheExponential)
{
  constexpr double step {0.2};
  const State6 start {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const auto trial {rk89_step(
    0.0,
    start,
    step,
    1.0e-9,
    1.0e-5,
    1000.0,
    [](const double, const State6& state) { return state; })};
  EXPECT_LT(std::abs(trial.state[0] - std::exp(step)), 1.0e-12);
  for (std::size_t index {1}; index < trial.state.size(); ++index)
  {
    EXPECT_NEAR(trial.state[index], 0.0, 1.0e-15);
  }
}

} // namespace Propagation
} // namespace Astrodynamics
} // namespace GoogleUnitTests
