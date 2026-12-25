//------------------------------------------------------------------------------
/// \file Nozzle_tests.cpp
/// \brief The nozzle and the flight engine against the gas dynamics they stand
///   for.
///
/// Derivation: documents/derivations/NozzlePerformance.md; an equation number
/// in parentheses is one of that note. The Rust twin is tested with closed
/// forms, quadratures and an independent root finder. The questions here are
/// others: what the gas loses in enthalpy, how hard the wall of a drawn bell is
/// pushed, which smaller nozzle a separated one equals.
//------------------------------------------------------------------------------
#include "Numerical/ODE/StateVector.h"
#include "Propulsion/LiquidRocketEngine/FlightEngine.h"
#include "Propulsion/LiquidRocketEngine/Nozzle/Contour.h"
#include "Propulsion/LiquidRocketEngine/Nozzle/Divergence.h"
#include "Propulsion/LiquidRocketEngine/Nozzle/Performance.h"
#include "Propulsion/LiquidRocketEngine/Nozzle/Separation.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace Propulsion::LiquidRocketEngine;
using namespace Propulsion::LiquidRocketEngine::Nozzle;

using Propulsion::SolidRocketMotor::area_ratio_at_mach;
using Propulsion::SolidRocketMotor::critical_pressure_ratio;
using Propulsion::SolidRocketMotor::flow_function;
using Propulsion::SolidRocketMotor::static_to_stagnation_pressure_ratio;

namespace GoogleUnitTests
{
namespace LiquidRocketEngineNozzle
{

// A CUDA kernel receives these by memcpy.
static_assert(std::is_trivially_copyable_v<SeparationCriterion<double>>);
static_assert(std::is_trivially_copyable_v<FlightEngine<double>>);
static_assert(std::is_trivially_copyable_v<FlightEngine<float>>);
static_assert(std::is_trivially_copyable_v<EngineOutput<double>>);
static_assert(std::is_standard_layout_v<FlightEngine<double>>);

constexpr double pi {std::numbers::pi};
constexpr double degree {pi / 180.0};
constexpr double sea_level {101325.0};
constexpr double nan_value {std::numeric_limits<double>::quiet_NaN()};
constexpr double infinity {std::numeric_limits<double>::infinity()};
constexpr std::array<double, 6> heat_capacity_ratios {
  1.02, 1.1, 1.135, 1.2, 1.4, 5.0 / 3.0};

#define EXPECT_RELATIVE(computed, expected, tolerance) \
  EXPECT_NEAR(computed, expected, (tolerance) * std::abs(expected))

/// A perfect gas at rest, in SI units. Its states follow from entropy and
/// energy with the pressure as the free variable. No Mach number appears.
struct GasAtRest
{
  double pressure;
  double temperature;
  double gas_constant;
  double gamma;

  double temperature_at(const double p) const
  {
    return temperature * std::pow(p / pressure, (gamma - 1.0) / gamma);
  }

  double velocity_at(const double p) const
  {
    const double specific_heat {gamma * gas_constant / (gamma - 1.0)};
    return std::sqrt(
      2.0 * specific_heat * (temperature - temperature_at(p)));
  }

  double mass_flux_at(const double p) const
  {
    return p / (gas_constant * temperature_at(p)) * velocity_at(p);
  }
};

GasAtRest hot_gas(const double gamma)
{
  return GasAtRest {2.0e7, 3700.0, 375.0, gamma};
}

/// Where a function with a single peak has it, by golden section.
double location_of_peak(
  const std::function<double(double)>& f,
  double lower,
  double upper)
{
  const double section {(std::sqrt(5.0) - 1.0) / 2.0};
  double left {upper - section * (upper - lower)};
  double right {lower + section * (upper - lower)};
  for (int i {0}; i < 80; ++i)
  {
    if (f(left) < f(right))
    {
      lower = left;
      left = right;
      right = lower + section * (upper - lower);
    }
    else
    {
      upper = right;
      right = left;
      left = upper - section * (upper - lower);
    }
  }
  return (lower + upper) / 2.0;
}

double simpson(
  const std::function<double(double)>& f,
  const double from,
  const double to,
  const int intervals)
{
  const double width {(to - from) / intervals};
  double sum {f(from) + f(to)};
  for (int i {1}; i < intervals; ++i)
  {
    sum += (i % 2 == 1 ? 4.0 : 2.0) * f(from + i * width);
  }
  return sum * width / 3.0;
}

/// Throat radius 1, arcs of Rao's radii except where given.
BellContourParameters<double> bell(
  const double expansion_ratio,
  const double length_fraction,
  const double inflection_degrees,
  const double exit_degrees,
  const double downstream_arc_ratio = rao_downstream_arc_ratio)
{
  return BellContourParameters<double> {
    1.0,
    expansion_ratio,
    length_fraction,
    inflection_degrees * degree,
    exit_degrees * degree,
    35.0 * degree,
    rao_upstream_arc_ratio,
    downstream_arc_ratio};
}

const std::vector<BellContourParameters<double>> bells {
  bell(10.0, 0.8, 25.0, 10.0),
  bell(34.34, 0.7591, 32.0, 6.0, 0.3),
  bell(80.0, 0.8, 33.0, 7.0),
  bell(50.0, 0.6, 39.0, 18.0, 0.4),
  bell(3.0, 1.0, 20.0, 12.0)};

//------------------------------------------------------------------------------
// Expansion
//------------------------------------------------------------------------------

TEST(NozzlePerformanceTests, AChokedThroatPassesTheLargestMassFlux)
{
  for (const double gamma : heat_capacity_ratios)
  {
    const GasAtRest gas {hot_gas(gamma)};
    const auto flux = [&gas](const double p)
    {
      return gas.mass_flux_at(p);
    };
    const double throat_pressure {
      location_of_peak(flux, 0.3 * gas.pressure, 0.9 * gas.pressure)};
    EXPECT_RELATIVE(
      throat_pressure,
      critical_pressure_ratio(gamma) * gas.pressure,
      1.0e-7);
    EXPECT_RELATIVE(
      gas.pressure / characteristic_velocity(375.0, 3700.0, gamma),
      flux(throat_pressure),
      1.0e-13);
  }
}

TEST(NozzlePerformanceTests, ThrustIsTheExhaustMomentumAndThePressureOnTheExit)
{
  constexpr double throat_area {0.04};
  for (const double gamma : heat_capacity_ratios)
  {
    const GasAtRest gas {hot_gas(gamma)};
    const double mass_flow {throat_area * gas.pressure /
      characteristic_velocity(375.0, 3700.0, gamma)};
    for (const double pressure_ratio : {0.3, 0.05, 2.0e-3, 1.0e-4})
    {
      const double exit_pressure {pressure_ratio * gas.pressure};
      const double exit_area {mass_flow / gas.mass_flux_at(exit_pressure)};
      const NozzleExpansion<double> nozzle {exit_area / throat_area, gamma};
      EXPECT_RELATIVE(nozzle.exit_pressure_ratio(), pressure_ratio, 1.0e-12);
      for (const double ambient_pressure : {0.0, 3.0e4, sea_level})
      {
        const double thrust {mass_flow * gas.velocity_at(exit_pressure) +
          (exit_pressure - ambient_pressure) * exit_area};
        const double coefficient {
          nozzle.thrust_coefficient(1.0, ambient_pressure / gas.pressure)};
        EXPECT_NEAR(
          coefficient * gas.pressure * throat_area,
          thrust,
          1.0e-12 * mass_flow * gas.velocity_at(exit_pressure));
        EXPECT_NEAR(
          specific_impulse(
            coefficient,
            characteristic_velocity(375.0, 3700.0, gamma)),
          thrust / (mass_flow * 9.80665),
          1.0e-9);
      }
    }
  }
}

// Eq. (2.7) on a wall that was drawn: the pressure on the bell, station by
// station, is the thrust it adds to that of a bare throat.
TEST(NozzlePerformanceTests, TheWallOfADrawnBellCarriesItsShareOfTheThrust)
{
  for (const double gamma : {1.135, 1.2, 1.4})
  {
    for (const BellContourParameters<double>& parameters : bells)
    {
      const BellContour<double> contour {parameters};
      const auto axial_force = [&contour, gamma](const double x)
      {
        const WallPoint<double> wall {contour.wall_point(x).value()};
        const double area_ratio {std::max(1.0, wall.radius * wall.radius)};
        // Over p_c A_t, with r_t = 1.
        return NozzleExpansion<double> {area_ratio, gamma}
          .exit_pressure_ratio() * 2.0 * wall.radius * wall.slope;
      };
      const double joint {contour.inflection_point()[0]};
      const double push {simpson(axial_force, 0.0, joint, 200) +
        simpson(axial_force, joint, contour.length(), 8000)};
      const NozzleExpansion<double> full {parameters.expansion_ratio, gamma};
      const NozzleExpansion<double> throat {1.0, gamma};
      EXPECT_RELATIVE(
        full.vacuum_thrust_coefficient() - throat.vacuum_thrust_coefficient(),
        push,
        1.0e-9);
    }
  }
}

TEST(NozzlePerformanceTests, NoOtherAreaRatioGivesMoreThrust)
{
  for (const double gamma : heat_capacity_ratios)
  {
    for (const double ambient : {0.2, 1.0 / 300.0, 1.0e-4})
    {
      const auto thrust = [gamma, ambient](const double logarithm)
      {
        return NozzleExpansion<double> {std::exp(logarithm), gamma}
          .thrust_coefficient(1.0, ambient);
      };
      const double best {location_of_peak(thrust, 0.0, 12.0)};
      const NozzleExpansion<double> matched {
        NozzleExpansion<double>::matched_to_ambient(ambient, gamma)};
      EXPECT_RELATIVE(std::exp(best), matched.expansion_ratio(), 2.0e-6);
      EXPECT_RELATIVE(
        thrust(best),
        matched.thrust_coefficient(1.0, ambient),
        1.0e-13);
      EXPECT_EQ(matched.exit_pressure_ratio(), ambient);
    }
  }
}

// At the critical ratio the matched nozzle is a bare throat, and the
// constructor accepts the area ratio it reports.
TEST(NozzlePerformanceTests, AnExpansionMatchedAtTheCriticalRatioIsABareThroat)
{
  for (int i {1}; i < 4000; ++i)
  {
    const double gamma {1.0 + 1.0e-3 * i};
    const NozzleExpansion<double> throat {
      NozzleExpansion<double>::matched_to_ambient(
        critical_pressure_ratio(gamma),
        gamma)};
    ASSERT_GE(throat.exit_mach_number(), 1.0);
    ASSERT_NEAR(throat.exit_mach_number(), 1.0, 1.0e-6);
    ASSERT_NEAR(throat.expansion_ratio(), 1.0, 1.0e-12);
    ASSERT_NO_THROW(
      (NozzleExpansion<double> {throat.expansion_ratio(), gamma}));
  }
}

// All the enthalpy as motion, v^2 = 2 c_p T_0. What is missing from it is the
// enthalpy still in the gas, which is T_0 / T(M).
TEST(NozzlePerformanceTests, ALongNozzleTendsToTheLargestExhaustVelocity)
{
  for (const double gamma : heat_capacity_ratios)
  {
    const double largest_velocity {
      std::sqrt(2.0 * gamma / (gamma - 1.0) * 375.0 * 3700.0)};
    const double limit {
      largest_velocity / characteristic_velocity(375.0, 3700.0, gamma)};
    double previous {0.0};
    for (const double expansion_ratio : {1.0, 10.0, 1.0e3, 1.0e6})
    {
      const NozzleExpansion<double> nozzle {expansion_ratio, gamma};
      const double mach_squared {
        nozzle.exit_mach_number() * nozzle.exit_mach_number()};
      const double cooling {1.0 + (gamma - 1.0) / 2.0 * mach_squared};
      const double coefficient {nozzle.vacuum_thrust_coefficient()};
      EXPECT_RELATIVE(
        nozzle.momentum_thrust_coefficient(),
        limit * std::sqrt(1.0 - 1.0 / cooling),
        1.0e-12);
      EXPECT_GT(coefficient, previous);
      EXPECT_LT(coefficient, limit);
      previous = coefficient;
    }
  }
}

TEST(NozzlePerformanceTests, AnUnchokedThroatIsAJetAtAmbientPressure)
{
  constexpr double throat_area {0.04};
  for (const double gamma : heat_capacity_ratios)
  {
    const GasAtRest gas {hot_gas(gamma)};
    const double scale {gas.pressure * throat_area};
    const double choked {
      scale / characteristic_velocity(375.0, 3700.0, gamma)};
    for (const double ratio : {critical_pressure_ratio(gamma), 0.7, 0.9, 0.99})
    {
      const double ambient_pressure {ratio * gas.pressure};
      const double mass_flow {
        gas.mass_flux_at(ambient_pressure) * throat_area};
      EXPECT_RELATIVE(
        unchoked_mass_flow_fraction(ratio, gamma) * choked,
        mass_flow,
        1.0e-12);
      EXPECT_RELATIVE(
        unchoked_thrust_coefficient(ratio, gamma) * scale,
        mass_flow * gas.velocity_at(ambient_pressure),
        1.0e-12);
    }
    EXPECT_EQ(unchoked_mass_flow_fraction(1.0, gamma), 0.0);
    EXPECT_EQ(unchoked_thrust_coefficient(1.0, gamma), 0.0);
  }
}

// Sutton 9e, Example 3-1 (section 3.2): k = 1.3, exit Mach number 2.52 at
// 0.1013 MPa needs 1.84 MPa and an area ratio of 3.02. Example 3-2 (section
// 3.3): 2.068 MPa, 2222 K, k = 1.30, R = 345.7 J/(kg K), 1 kg/s, expanded to
// 0.1013 MPa, gives 1827 m/s and 1827 N.
TEST(NozzlePerformanceTests, SuttonExamples31And32)
{
  EXPECT_NEAR(
    0.1013 / static_to_stagnation_pressure_ratio(2.52, 1.3),
    1.84,
    5.0e-3);
  EXPECT_NEAR(area_ratio_at_mach(2.52, 1.3), 3.02, 5.0e-3);

  const double ratio {0.1013 / 2.068};
  const NozzleExpansion<double> nozzle {
    NozzleExpansion<double>::matched_to_ambient(ratio, 1.3)};
  EXPECT_NEAR(
    nozzle.thrust_coefficient(1.0, ratio) *
      characteristic_velocity(345.7, 2222.0, 1.3),
    1827.0,
    0.5);
}

// Sutton 9e, Appendix 3: from p_2 / p_1 alone, the exhaust velocity, the area
// ratio and the thrust coefficient at optimum expansion.
TEST(NozzlePerformanceTests, SuttonAppendix3)
{
  for (const double k : heat_capacity_ratios)
  {
    for (const double ratio : {1.0 / 14.0, 1.0 / 68.06, 1.0 / 2000.0})
    {
      const double work {1.0 - std::pow(ratio, (k - 1.0) / k)};
      const double velocity {
        std::sqrt(2.0 * k / (k - 1.0) * 375.0 * 3700.0 * work)};
      const double inverse_area_ratio {
        std::pow((k + 1.0) / 2.0, 1.0 / (k - 1.0)) *
        std::pow(ratio, 1.0 / k) *
        std::sqrt((k + 1.0) / (k - 1.0) * work)};
      const double coefficient {std::sqrt(
        2.0 * k * k / (k - 1.0) *
        std::pow(2.0 / (k + 1.0), (k + 1.0) / (k - 1.0)) * work)};
      const NozzleExpansion<double> nozzle {
        NozzleExpansion<double>::matched_to_ambient(ratio, k)};
      EXPECT_RELATIVE(
        nozzle.expansion_ratio(),
        1.0 / inverse_area_ratio,
        1.0e-12);
      EXPECT_RELATIVE(
        nozzle.thrust_coefficient(1.0, ratio),
        coefficient,
        1.0e-12);
      EXPECT_RELATIVE(
        characteristic_velocity(375.0, 3700.0, k) * coefficient,
        velocity,
        1.0e-12);
    }
  }
}

TEST(NozzlePerformanceTests, AnExpansionThatCannotBeIsRefused)
{
  for (const double bad : {0.999, -1.0, 0.0, nan_value, infinity})
  {
    EXPECT_THROW((NozzleExpansion<double> {bad, 1.2}), std::invalid_argument);
  }
  for (const double bad : {1.0, 0.0, nan_value, infinity})
  {
    EXPECT_THROW((NozzleExpansion<double> {10.0, bad}), std::invalid_argument);
    EXPECT_THROW(
      NozzleExpansion<double>::matched_to_ambient(0.01, bad),
      std::invalid_argument);
  }
  for (const double bad : {0.0, -0.1, 0.57, nan_value})
  {
    EXPECT_THROW(
      NozzleExpansion<double>::matched_to_ambient(bad, 1.2),
      std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// Divergence
//------------------------------------------------------------------------------

// Every particle crosses the spherical cap at the same speed, so the mean axial
// direction is the plane exit area over the area of the cap, 2 pi rho h.
TEST(NozzleDivergenceTests, TheConeFactorIsThePlaneExitOverTheSphericalCap)
{
  for (const double half_angle : {0.05, 0.2, 15.0 * degree, 0.6, 1.2})
  {
    const double exit_radius {1.7};
    const double apex_to_exit_plane {exit_radius / std::tan(half_angle)};
    const double sphere_radius {std::hypot(exit_radius, apex_to_exit_plane)};
    const double height {sphere_radius - apex_to_exit_plane};
    EXPECT_RELATIVE(
      conical_divergence_factor(half_angle),
      exit_radius * exit_radius / (2.0 * sphere_radius * height),
      1.0e-13);
  }
  EXPECT_EQ(conical_divergence_factor(0.0), 1.0);
}

// Eq. (3.3) is the thrust of a source flow, exactly. The factor on the momentum
// alone misses it by (3.4), whose share of the error tends to one.
TEST(NozzleDivergenceTests, TheFactorOnTheMomentumIsRightToSecondOrder)
{
  for (const auto& [gamma, expansion_ratio] : std::vector<std::array<double, 2>>
    {{1.2, 34.34}, {1.135, 80.0}, {1.4, 5.0}})
  {
    const NozzleExpansion<double> plane {expansion_ratio, gamma};
    const double mach_squared {
      plane.exit_mach_number() * plane.exit_mach_number()};
    double previous {infinity};
    for (const double half_angle : {24.0 * degree, 12.0 * degree, 6.0 * degree})
    {
      const double factor {conical_divergence_factor(half_angle)};
      const NozzleExpansion<double> cap {expansion_ratio / factor, gamma};
      const double difference {factor * cap.vacuum_thrust_coefficient() -
        plane.thrust_coefficient(factor, 0.0)};
      const double second_order {-0.5 * plane.exit_pressure_ratio() *
        expansion_ratio * gamma * mach_squared / (mach_squared - 1.0) *
        (1.0 - factor) * (1.0 - factor)};
      const double error {std::abs(difference / second_order - 1.0)};
      EXPECT_LT(error, 0.3 * previous);
      previous = error;
    }
    EXPECT_LT(previous, 0.01);
  }
}

// Sutton 9e Table 3-3 (p. 78), read from method-of-characteristics charts.
TEST(NozzleDivergenceTests, DrawnBellsFollowSuttonsTable)
{
  struct Row
  {
    BellContourParameters<double> parameters;
    double printed;
    double tolerance;
  };
  for (const auto& [parameters, printed, tolerance] : std::vector<Row> {
    {bell(10.0, 0.8, 25.0, 10.0, 0.4), 0.985, 0.001},
    {bell(25.0, 0.8, 30.0, 8.0, 0.4), 0.987, 0.001},
    {bell(50.0, 0.8, 32.0, 7.5, 0.4), 0.988, 0.001},
    {bell(10.0, 0.6, 32.5, 14.0, 0.4), 0.961, 0.012},
    {bell(25.0, 0.6, 36.0, 17.0, 0.4), 0.968, 0.012},
    {bell(50.0, 0.6, 39.0, 18.0, 0.4), 0.974, 0.012}})
  {
    EXPECT_NEAR(
      BellContour<double> {parameters}.divergence_factor(),
      printed,
      tolerance);
  }
  EXPECT_EQ(
    contoured_divergence_factor(0.2, 0.2),
    conical_divergence_factor(0.2));
}

//------------------------------------------------------------------------------
// Separation
//------------------------------------------------------------------------------

const std::vector<SeparationCriterion<double>> laws {
  SeparationCriterion<double>::stark(),
  SeparationCriterion<double>::summerfield(),
  SeparationCriterion<double>::constant_pressure_ratio(1.0 / 2.75),
  make_separation_criterion(0.7, 0.5)};

// Mass, momentum and energy across a shock in SI. The momentum flux
// P = p + G v and the energy H = c_p T + v^2 / 2 make a quadratic in v whose
// roots are the velocities on the two sides.
TEST(NozzleSeparationTests, AShockKeepsMassMomentumAndEnergy)
{
  constexpr double gas_constant {375.0};
  for (const double gamma : heat_capacity_ratios)
  {
    const double specific_heat {gamma * gas_constant / (gamma - 1.0)};
    for (const double mach : {1.0, 1.3, 2.5, 6.0})
    {
      const double pressure {2.0e4};
      const double temperature {900.0};
      const double velocity {
        mach * std::sqrt(gamma * gas_constant * temperature)};
      const double mass_flux {
        pressure / (gas_constant * temperature) * velocity};
      const double impulse {pressure + mass_flux * velocity};
      const double energy {
        specific_heat * temperature + velocity * velocity / 2.0};
      const double velocity_behind {
        energy / ((specific_heat / gas_constant - 0.5) * velocity)};
      EXPECT_RELATIVE(
        normal_shock_pressure_ratio(mach, gamma) * pressure,
        impulse - mass_flux * velocity_behind,
        1.0e-12);
    }
  }
}

// Choose the station first: the law then fixes the ambient pressure, and the
// solver has to come back to the station.
TEST(NozzleSeparationTests, TheSolverReturnsToAStationChosenBeforehand)
{
  int stations {0};
  for (const double gamma : heat_capacity_ratios)
  {
    const double tolerance {gamma < 1.05 ? 1.0e-11 : 3.0e-13};
    for (const SeparationCriterion<double>& law : laws)
    {
      for (double mach {1.001}; mach < 30.0; mach *= 1.1)
      {
        const double ambient {
          static_to_stagnation_pressure_ratio(mach, gamma) /
          separation_pressure_ratio(law, mach)};
        if (ambient <= critical_pressure_ratio(gamma) && ambient > 1.0e-300)
        {
          ++stations;
          EXPECT_RELATIVE(
            separation_mach_number(law, ambient, gamma),
            mach,
            tolerance);
        }
      }
    }
  }
  EXPECT_GT(stations, 600);
}

TEST(NozzleSeparationTests, SchmuckersLawCrossesOneBelowItsRange)
{
  // (1.88 M - 1)^-0.64 is one half where 1.88 M - 1 = 2^(1 / 0.64).
  EXPECT_NEAR(
    schmucker_pressure_ratio((1.0 + std::exp2(1.0 / 0.64)) / 1.88),
    0.5,
    1.0e-15);
  EXPECT_NEAR(schmucker_pressure_ratio(2.0 / 1.88), 1.0, 1.0e-14);
  EXPECT_EQ(
    separation_pressure_ratio(SeparationCriterion<double>::summerfield(), 7.0),
    0.4);
  EXPECT_NEAR(
    separation_pressure_ratio(SeparationCriterion<double>::stark(), 4.0),
    0.25,
    1.0e-16);
}

// Eq. (4.5) with a momentum factor below one: the freed wall gives back the
// pressure it lacked, and the momentum loss that grew along it.
TEST(NozzleSeparationTests, FreeingTheWallAddsThrust)
{
  int freed {0};
  for (const double gamma : {1.135, 1.4})
  {
    for (const double momentum_factor : {1.0, 0.97, 0.6})
    {
      const NozzleExpansion<double> nozzle {80.0, gamma};
      for (const double ambient : {0.01, 0.1, 0.4})
      {
        for (const SeparationCriterion<double>& law : laws)
        {
          const double station {separation_mach_number(law, ambient, gamma)};
          if (station >= nozzle.exit_mach_number())
          {
            continue;
          }
          ++freed;
          const auto gain_per_mach = [=](const double mach)
          {
            const double pressure {
              static_to_stagnation_pressure_ratio(mach, gamma)};
            const double cooling {1.0 + (gamma - 1.0) / 2.0 * mach * mach};
            // d epsilon / dM = epsilon (M^2 - 1) / (M T).
            const double widening {
              area_ratio_at_mach(mach, gamma) / (mach * cooling)};
            return widening * ((ambient - pressure) * (mach * mach - 1.0) +
              (1.0 - momentum_factor) * pressure * gamma * mach * mach);
          };
          const double gain {
            separated_thrust_coefficient(
              station,
              momentum_factor,
              ambient,
              gamma) -
            nozzle.thrust_coefficient(momentum_factor, ambient)};
          EXPECT_GT(gain, 0.0);
          EXPECT_RELATIVE(
            gain,
            simpson(
              gain_per_mach,
              station,
              nozzle.exit_mach_number(),
              2000),
            1.0e-9);
        }
      }
    }
  }
  EXPECT_EQ(freed, 72);
}

// A constant ratio kappa is admissible down to 1 / Psi(M), where M is the
// station at which the pressure behind a normal shock is the critical pressure:
// pi(M) Psi(M) = pi*. For gamma = 1 that is M^2 exp((1 - M^2) / 2) = 1 with
// 1 / M^2 = 0.28467.
TEST(NozzleSeparationTests, TheLeastConstantRatioIsThatOfAShockAtTheThroat)
{
  for (const double gamma : {1.0001, 1.02, 1.1, 1.2, 1.4, 5.0 / 3.0})
  {
    double lower {1.2};
    double upper {4.0};
    for (int i {0}; i < 100; ++i)
    {
      const double middle {(lower + upper) / 2.0};
      if (static_to_stagnation_pressure_ratio(middle, gamma) *
          normal_shock_pressure_ratio(middle, gamma) >
        critical_pressure_ratio(gamma))
      {
        lower = middle;
      }
      else
      {
        upper = middle;
      }
    }
    const double least {1.0 / normal_shock_pressure_ratio(lower, gamma)};
    if (gamma == 1.0001)
    {
      EXPECT_NEAR(least, 0.28467, 5.0e-5);
    }
    using Law = SeparationCriterion<double>;
    EXPECT_TRUE(admitted_by_normal_shock(
      Law::constant_pressure_ratio(least * (1.0 + 1.0e-6)), gamma));
    EXPECT_FALSE(admitted_by_normal_shock(
      Law::constant_pressure_ratio(least * (1.0 - 1.0e-6)), gamma));
  }
}

// Stark's law asks for exactly a normal shock of Mach 1 at the throat, for
// every gas. Near gamma = 1 the root is nearly double and rounding moves it.
TEST(NozzleSeparationTests, StarksLawIsAdmittedForEveryGas)
{
  for (const double gamma : {1.0001, 1.001, 1.01, 1.1, 1.3, 5.0 / 3.0, 3.0})
  {
    EXPECT_TRUE(admitted_by_normal_shock(
      SeparationCriterion<double>::stark(), gamma)) << gamma;
  }
  for (const float gamma : {1.001F, 1.02F, 1.2F, 1.4F, 1.66F})
  {
    EXPECT_TRUE(admitted_by_normal_shock(
      SeparationCriterion<float>::stark(), gamma)) << gamma;
  }
}

TEST(NozzleSeparationTests, ALawOutsideItsDomainIsRefused)
{
  for (const double bad : {0.0, -0.4, 1.01, nan_value})
  {
    EXPECT_THROW(
      SeparationCriterion<double>::constant_pressure_ratio(bad),
      std::invalid_argument);
  }
  for (const double bad : {-0.1, 1.1, nan_value})
  {
    EXPECT_THROW(make_separation_criterion(0.4, bad), std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// Contour
//------------------------------------------------------------------------------

// The line from where two tangents of a parabola meet to the middle of their
// chord is parallel to its axis. Along that axis and across it, the wall must
// be a quadratic function; the end tangent and the lip fix its coefficients.
TEST(NozzleContourTests, TheWallBeyondTheArcIsAParabola)
{
  for (const BellContourParameters<double>& parameters : bells)
  {
    const BellContour<double> contour {parameters};
    const std::array<double, 2> n {contour.inflection_point()};
    const std::array<double, 2> q {contour.control_point()};
    const std::array<double, 2> e {contour.exit_point()};
    std::array<double, 2> axis {
      (n[0] + e[0]) / 2.0 - q[0],
      (n[1] + e[1]) / 2.0 - q[1]};
    const double norm {std::hypot(axis[0], axis[1])};
    axis = {axis[0] / norm, axis[1] / norm};
    // Coordinates of a point along the axis and across it, from N.
    const auto turned = [&](const double x, const double y)
    {
      return std::array<double, 2> {
        axis[0] * (x - n[0]) + axis[1] * (y - n[1]),
        -axis[1] * (x - n[0]) + axis[0] * (y - n[1])};
    };
    const auto [q_along, q_across] = turned(q[0], q[1]);
    const auto [e_along, e_across] = turned(e[0], e[1]);
    const double linear {q_along / q_across};
    const double quadratic {
      (e_along - linear * e_across) / (e_across * e_across)};
    for (int i {1}; i < 60; ++i)
    {
      const double x {n[0] + (contour.length() - n[0]) * i / 60.0};
      const WallPoint<double> wall {contour.wall_point(x).value()};
      const auto [along, across] = turned(x, wall.radius);
      EXPECT_NEAR(
        along,
        (linear + quadratic * across) * across,
        1.0e-12 * contour.length());
      // The slope, turned back from d along / d across.
      const double tangent {linear + 2.0 * quadratic * across};
      EXPECT_NEAR(
        wall.slope,
        (axis[1] * tangent + axis[0]) / (axis[0] * tangent - axis[1]),
        1.0e-11);
    }
  }
}

struct Measures
{
  double length;
  double area;
  double volume;
};

/// Chords between points of the wall, turned about the axis into frusta.
Measures inscribed_frusta(
  const BellContour<double>& contour,
  const double from,
  const double to,
  const int pieces)
{
  Measures sum {0.0, 0.0, 0.0};
  double previous_x {from};
  double previous {contour.wall_point(from).value().radius};
  for (int i {1}; i <= pieces; ++i)
  {
    const double x {i == pieces ? to : from + (to - from) * i / pieces};
    const double radius {contour.wall_point(x).value().radius};
    const double chord {std::hypot(x - previous_x, radius - previous)};
    sum.length += chord;
    sum.area += pi * (radius + previous) * chord;
    sum.volume += pi * (x - previous_x) / 3.0 *
      (radius * radius + radius * previous + previous * previous);
    previous_x = x;
    previous = radius;
  }
  return sum;
}

/// The error of the frusta is of second order in the width, then of fourth.
Measures drawn_measures(
  const BellContour<double>& contour,
  const double from,
  const double to)
{
  const Measures coarse {inscribed_frusta(contour, from, to, 2000)};
  const Measures fine {inscribed_frusta(contour, from, to, 4000)};
  return Measures {
    fine.length + (fine.length - coarse.length) / 3.0,
    fine.area + (fine.area - coarse.area) / 3.0,
    fine.volume + (fine.volume - coarse.volume) / 3.0};
}

TEST(NozzleContourTests, LengthAreaAndVolumeAreThoseOfTheDrawnWall)
{
  for (const BellContourParameters<double>& parameters : bells)
  {
    const BellContour<double> contour {parameters};
    const double joint {contour.inflection_point()[0]};
    const Measures arc {drawn_measures(contour, 0.0, joint)};
    const Measures parabola {drawn_measures(contour, joint, contour.length())};
    EXPECT_RELATIVE(
      contour.wall_length(), arc.length + parabola.length, 1.0e-10);
    EXPECT_RELATIVE(
      contour.surface_area(), arc.area + parabola.area, 1.0e-10);
    EXPECT_RELATIVE(
      contour.volume(), arc.volume + parabola.volume, 1.0e-10);

    const ThroatArc<double>& upstream {contour.upstream_arc()};
    const Measures entrance {
      drawn_measures(contour, -upstream.axial_extent(), 0.0)};
    EXPECT_RELATIVE(upstream.length(), entrance.length, 1.0e-10);
    EXPECT_RELATIVE(upstream.surface_area(), entrance.area, 1.0e-10);
    EXPECT_RELATIVE(upstream.volume(), entrance.volume, 1.0e-10);
  }
}

TEST(NozzleContourTests, TheWallHasNoStepAndNoKink)
{
  for (const BellContourParameters<double>& parameters : bells)
  {
    const BellContour<double> contour {parameters};
    const double joint {contour.inflection_point()[0]};
    for (const double x : {0.0, joint})
    {
      const WallPoint<double> before {
        contour.wall_point(std::nextafter(x, -infinity)).value()};
      const WallPoint<double> behind {
        contour.wall_point(std::nextafter(x, infinity)).value()};
      EXPECT_RELATIVE(before.radius, behind.radius, 1.0e-15);
      EXPECT_NEAR(before.slope, behind.slope, 1.0e-14);
    }
    EXPECT_EQ(contour.wall_point(0.0).value().radius, 1.0);
    EXPECT_EQ(contour.wall_point(0.0).value().slope, 0.0);
    EXPECT_NEAR(
      std::atan(contour.wall_point(joint).value().slope),
      parameters.inflection_angle,
      1.0e-14);
    const WallPoint<double> lip {contour.wall_point(contour.length()).value()};
    EXPECT_NEAR(std::atan(lip.slope), parameters.exit_angle, 1.0e-13);
    EXPECT_RELATIVE(
      lip.radius * lip.radius, parameters.expansion_ratio, 1.0e-13);
    EXPECT_NEAR(
      std::atan(contour.wall_point(
        -contour.upstream_arc().axial_extent()).value().slope),
      -parameters.convergence_angle,
      1.0e-14);
    // The percent bell is measured on the 15-degree cone.
    EXPECT_RELATIVE(
      contour.length() * std::tan(15.0 * degree),
      parameters.length_fraction *
        (std::sqrt(parameters.expansion_ratio) - 1.0),
      1.0e-14);
  }
}

// The 2019 Raptor booster bell in units of its throat radius of 4.362 in:
// downstream arc 1.309 in, 32 and 6 degrees, length 60.06 in, area ratio 34.34
// (Exhaust Plume Calculations for SpaceX Raptor Booster Engine, report
// 2019-001b, Table 1; section 9 of the note). References: the parabola turned
// onto its own axis and integrated there, Python with SciPy 1.18.1 quad.
TEST(NozzleContourTests, APublishedBellInUnitsOfItsThroat)
{
  BellContourParameters<double> parameters {
    bell(34.34, 1.0, 32.0, 6.0, 1.309 / 4.362)};
  parameters.length_fraction =
    60.06 / 4.362 / reference_cone_length(1.0, 34.34);
  const BellContour<double> contour {parameters};
  EXPECT_NEAR(contour.control_point()[0], 6.669614530, 1.0e-9);
  EXPECT_NEAR(contour.control_point()[1], 5.113867757, 1.0e-9);
  EXPECT_NEAR(contour.length(), 13.768913343, 1.0e-9);
  EXPECT_NEAR(contour.wall_length(), 14.730932914, 1.0e-9);
  EXPECT_NEAR(contour.surface_area(), 364.760047191, 1.0e-8);
  EXPECT_NEAR(contour.volume(), 783.290610685, 1.0e-8);
}

TEST(NozzleContourTests, ThereIsNoWallBeyondTheEnds)
{
  const BellContour<double> contour {bells[0]};
  const double entrance {-contour.upstream_arc().axial_extent()};
  for (const double x : {
    1.0001 * entrance, 1.0001 * contour.length(), nan_value, -infinity,
    infinity})
  {
    EXPECT_FALSE(contour.wall_point(x).has_value());
  }
  EXPECT_TRUE(contour.wall_point(entrance).has_value());
  EXPECT_TRUE(contour.wall_point(contour.length()).has_value());
}

TEST(NozzleContourTests, AWallThatCannotBeDrawnIsRefused)
{
  using Parameters = BellContourParameters<double>;
  const auto refused = [](const auto& change)
  {
    Parameters parameters {bells[0]};
    change(parameters);
    EXPECT_THROW(BellContour<double> {parameters}, std::invalid_argument);
  };
  refused([](Parameters& p) { p.throat_radius = 0.0; });
  refused([](Parameters& p) { p.throat_radius = nan_value; });
  refused([](Parameters& p) { p.throat_radius = infinity; });
  refused([](Parameters& p) { p.expansion_ratio = 1.0; });
  refused([](Parameters& p) { p.expansion_ratio = nan_value; });
  refused([](Parameters& p) { p.length_fraction = 0.0; });
  refused([](Parameters& p) { p.length_fraction = infinity; });
  // Too short for the first angle, too long for the last.
  refused([](Parameters& p) { p.length_fraction = 0.3; });
  refused([](Parameters& p) { p.length_fraction = 1.6; });
  refused([](Parameters& p) { p.inflection_angle = pi / 2.0; });
  refused([](Parameters& p) { p.inflection_angle = p.exit_angle; });
  refused([](Parameters& p) { p.exit_angle = -0.01; });
  refused([](Parameters& p) { p.exit_angle = nan_value; });
  refused([](Parameters& p) { p.convergence_angle = 1.6; });
  refused([](Parameters& p) { p.upstream_arc_ratio = 0.0; });
  refused([](Parameters& p) { p.downstream_arc_ratio = -0.382; });
}

//------------------------------------------------------------------------------
// Flight engine
//------------------------------------------------------------------------------

/// The gas of the note's estimate, section 6.6, with the area ratio, the loss
/// and the law left open.
FlightEngineParameters<double> methane_engine(
  const double expansion_ratio,
  const double efficiency = 0.9662,
  const SeparationCriterion<double> law = SeparationCriterion<double>::stark())
{
  return FlightEngineParameters<double> {
    3.0e7,
    0.0385,
    0.0385 * expansion_ratio,
    1825.6,
    1.135,
    efficiency,
    3.6,
    0.4,
    1.1,
    0.08,
    law};
}

// Newton's second law on the gas, in SI: the losses are taken from the exhaust
// momentum, the pressure pushes in full.
TEST(FlightEngineTests, AFullNozzleDeliversItsMomentumBalance)
{
  constexpr double momentum_factor {0.965};
  for (const double expansion_ratio : {1.0, 4.0, 34.34, 80.0})
  {
    FlightEngineParameters<double> parameters {
      methane_engine(expansion_ratio)};
    const double gamma {parameters.heat_capacity_ratio};
    const double throat_area {parameters.throat_area};
    // R T_0 of a gas with this characteristic velocity.
    const double root {
      parameters.characteristic_velocity * flow_function(gamma)};
    const NozzleExpansion<double> nozzle {expansion_ratio, gamma};
    parameters.thrust_coefficient_efficiency =
      nozzle.efficiency_from_momentum_factor(momentum_factor);
    const FlightEngine<double> engine {make_flight_engine(parameters)};
    EXPECT_RELATIVE(engine.momentum_factor, momentum_factor, 1.0e-13);
    for (const double chamber_pressure : {1.6e7, 3.0e7})
    {
      const GasAtRest gas {chamber_pressure, root * root / 375.0, 375.0, gamma};
      const double exit_pressure {
        nozzle.exit_pressure_ratio() * chamber_pressure};
      const double mass_flow {
        gas.mass_flux_at(exit_pressure) * expansion_ratio * throat_area};
      for (const double ambient_pressure : {0.0, 600.0, 2.6e4})
      {
        const EngineOutput<double> output {
          engine_output(engine, chamber_pressure, ambient_pressure)};
        EXPECT_FALSE(output.separated);
        EXPECT_RELATIVE(output.exit_pressure, exit_pressure, 1.0e-14);
        EXPECT_RELATIVE(output.mass_flow, mass_flow, 1.0e-12);
        EXPECT_RELATIVE(
          output.thrust,
          momentum_factor * mass_flow * gas.velocity_at(exit_pressure) +
            (exit_pressure - ambient_pressure) * expansion_ratio * throat_area,
          1.0e-12);
      }
    }
  }
}

TEST(FlightEngineTests, NothingFlowsWithoutOverpressure)
{
  const FlightEngine<double> engine {make_flight_engine(methane_engine(34.34))};
  for (const auto& [chamber_pressure, ambient_pressure] :
    std::vector<std::array<double, 2>> {
      {0.0, 0.0},
      {0.0, sea_level},
      {-5.0, 0.0},
      {sea_level, sea_level},
      {0.9 * sea_level, sea_level}})
  {
    const EngineOutput<double> output {
      engine_output(engine, chamber_pressure, ambient_pressure)};
    EXPECT_EQ(output.thrust, 0.0);
    EXPECT_EQ(output.mass_flow, 0.0);
    EXPECT_EQ(output.exit_pressure, ambient_pressure);
    EXPECT_FALSE(output.separated);
  }
}

// Sutton's equivalent smaller nozzle (p. 69): cut the bell where the stream
// leaves it, and the engine that remains flows full with the same thrust, flow
// and loss.
TEST(FlightEngineTests, ASeparatedNozzleIsTheSmallerOneThatJustFlowsFull)
{
  for (const SeparationCriterion<double>& law : laws)
  {
    const FlightEngine<double> large {
      make_flight_engine(methane_engine(80.0, 0.95, law))};
    const double onset {sea_level / large.separation_onset_pressure_ratio};
    for (const double fraction : {0.03, 0.2, 0.7, 0.99})
    {
      const double chamber_pressure {fraction * onset};
      const EngineOutput<double> separated {
        engine_output(large, chamber_pressure, sea_level)};
      ASSERT_TRUE(separated.separated);
      EXPECT_EQ(separated.exit_pressure, sea_level);

      const double gamma {large.heat_capacity_ratio};
      const double station {separation_mach_number(
        law,
        sea_level / chamber_pressure,
        gamma)};
      const double cut {area_ratio_at_mach(station, gamma)};
      const FlightEngine<double> small {make_flight_engine(methane_engine(
        cut,
        NozzleExpansion<double> {cut, gamma}.efficiency_from_momentum_factor(
          large.momentum_factor),
        law))};
      const EngineOutput<double> full {engine_output(
        small,
        chamber_pressure * (1.0 + 1.0e-11),
        sea_level)};
      ASSERT_FALSE(full.separated);
      EXPECT_RELATIVE(separated.thrust, full.thrust, 5.0e-11);
      EXPECT_RELATIVE(separated.mass_flow, full.mass_flow, 2.0e-11);
      EXPECT_RELATIVE(
        full.exit_pressure,
        separation_pressure_ratio(law, station) * sea_level,
        1.0e-10);
    }
  }
}

// Section 4.4: for lambda gamma >= 1 the thrust can fall with rising chamber
// pressure only where the throat chokes, and with Stark's law not even there.
TEST(FlightEngineTests, MoreChamberPressureIsMoreThrustExceptAtChoking)
{
  std::vector<SeparationCriterion<double>> many {laws};
  many.push_back(make_separation_criterion(0.9, 1.0));
  many.push_back(make_separation_criterion(1.0, 0.0));
  many.push_back(make_separation_criterion(0.45, 0.3));
  int falls_at_choking {0};
  for (std::size_t i {0}; i < many.size(); ++i)
  {
    for (const double expansion_ratio : {1.0, 1.6, 34.34, 200.0})
    {
      // lambda gamma = 1.02.
      const FlightEngine<double> engine {make_flight_engine(methane_engine(
        expansion_ratio,
        NozzleExpansion<double> {expansion_ratio, 1.135}
          .efficiency_from_momentum_factor(1.02 / 1.135),
        many[i]))};
      double previous {0.0};
      double previous_ratio {1.0};
      for (int step {1}; step <= 30000; ++step)
      {
        const double ratio {std::pow(10.0, -1.0e-4 * step)};
        const double thrust {
          engine_output(engine, sea_level / ratio, sea_level).thrust};
        const bool chokes {
          previous_ratio > engine.critical_pressure_ratio &&
          ratio <= engine.critical_pressure_ratio};
        if (chokes && thrust < previous)
        {
          ++falls_at_choking;
          EXPECT_NE(i, 0U);
        }
        else
        {
          ASSERT_GT(thrust, previous) << i << ' ' << expansion_ratio;
        }
        previous = thrust;
        previous_ratio = ratio;
      }
    }
  }
  EXPECT_GT(falls_at_choking, 0);
}

// Section 4.4 for lambda = 1 and gamma = 1.2: 0.163 p_a A_t with a constant
// ratio of 0.4, nothing with Stark's law. And no jump where separation begins.
TEST(FlightEngineTests, JumpsAreWhereTheNoteSaysAndAsLarge)
{
  for (const bool constant_ratio : {false, true})
  {
    FlightEngineParameters<double> parameters {methane_engine(34.34, 1.0)};
    parameters.heat_capacity_ratio = 1.2;
    if (constant_ratio)
    {
      parameters.separation_criterion =
        SeparationCriterion<double>::summerfield();
    }
    const FlightEngine<double> engine {make_flight_engine(parameters)};
    const auto jump_at = [&engine](const double ambient_ratio)
    {
      const double chamber_pressure {sea_level / ambient_ratio};
      const double below {engine_output(
        engine, chamber_pressure * (1.0 - 1.0e-13), sea_level).thrust};
      const double above {engine_output(
        engine, chamber_pressure * (1.0 + 1.0e-13), sea_level).thrust};
      return (above - below) / (sea_level * engine.throat_area);
    };
    EXPECT_NEAR(
      jump_at(engine.critical_pressure_ratio),
      constant_ratio ? -0.163 : 0.0,
      constant_ratio ? 5.0e-4 : 1.0e-11);
    EXPECT_NEAR(
      jump_at(engine.separation_onset_pressure_ratio),
      0.0,
      1.0e-10);
  }
}

// Section 4.5 at its edge: momentum factors down to one half and laws close to
// what a normal shock allows, full, separated and unchoked.
TEST(FlightEngineTests, NoAcceptedEngineIsPulledBackwards)
{
  int accepted {0};
  int refused {0};
  for (const double gamma : {1.03, 1.135, 1.3, 1.6})
  {
    for (double coefficient {0.05}; coefficient < 1.01; coefficient += 0.05)
    {
      for (const double exponent : {0.0, 0.3, 0.7, 1.0})
      {
        for (const double expansion_ratio : {1.0, 1.4, 2.5, 60.0})
        {
          for (const double momentum_factor : {0.501, 0.6, 1.0})
          {
            FlightEngineParameters<double> parameters {
              methane_engine(expansion_ratio)};
            parameters.heat_capacity_ratio = gamma;
            parameters.separation_criterion = SeparationCriterion<double> {
              std::min(coefficient, 1.0), exponent};
            parameters.thrust_coefficient_efficiency =
              std::min(1.0, NozzleExpansion<double> {expansion_ratio, gamma}
                .efficiency_from_momentum_factor(momentum_factor));
            FlightEngine<double> engine {};
            try
            {
              engine = make_flight_engine(parameters);
            }
            catch (const std::invalid_argument&)
            {
              ++refused;
              continue;
            }
            ++accepted;
            for (int step {1}; step <= 300; ++step)
            {
              const double ratio {std::pow(10.0, -0.01 * step)};
              const EngineOutput<double> output {
                engine_output(engine, sea_level / ratio, sea_level)};
              ASSERT_GT(output.thrust, 0.0)
                << gamma << ' ' << coefficient << ' ' << exponent << ' '
                << expansion_ratio << ' ' << momentum_factor << ' ' << ratio;
              ASSERT_GT(output.mass_flow, 0.0);
            }
          }
        }
      }
    }
  }
  EXPECT_GT(accepted, 1500);
  EXPECT_GT(refused, 500);
}

TEST(FlightEngineTests, ThrustAndFlowScaleWithThePressures)
{
  const FlightEngine<double> engine {make_flight_engine(methane_engine(80.0))};
  for (const double chamber_pressure : {1.3e5, 1.0e6, 3.0e7})
  {
    const EngineOutput<double> one {
      engine_output(engine, chamber_pressure, sea_level)};
    const EngineOutput<double> three {
      engine_output(engine, 3.0 * chamber_pressure, 3.0 * sea_level)};
    EXPECT_RELATIVE(three.thrust, 3.0 * one.thrust, 1.0e-13);
    EXPECT_RELATIVE(three.mass_flow, 3.0 * one.mass_flow, 1.0e-14);
    EXPECT_RELATIVE(three.exit_pressure, 3.0 * one.exit_pressure, 1.0e-14);
    EXPECT_EQ(three.separated, one.separated);
  }
}

struct Tailoff
{
  double chamber_pressure;
  double propellant;
  double impulse;

  Tailoff add_scaled(const double factor, const Tailoff& direction) const
  {
    return Tailoff {
      chamber_pressure + factor * direction.chamber_pressure,
      propellant + factor * direction.propellant,
      impulse + factor * direction.impulse};
  }
};

// Shut down in vacuum, the engine still burns m_dot tau and gives F tau, both
// taken at the moment of the command.
TEST(FlightEngineTests, ShutdownInVacuumLeavesAnExponentialTail)
{
  const FlightEngine<double> engine {make_flight_engine(methane_engine(34.34))};
  const double start {engine.design_chamber_pressure};
  const double tau {engine.throttle_time_constant};
  const double command {commanded_chamber_pressure(engine, 0.0)};
  ASSERT_EQ(command, 0.0);
  const auto rate = [&](const double, const Tailoff& state)
  {
    const EngineOutput<double> output {
      engine_output(engine, state.chamber_pressure, 0.0)};
    return Tailoff {
      chamber_pressure_rate(engine, state.chamber_pressure, command),
      output.mass_flow,
      output.thrust};
  };
  const auto after = [&](const int steps)
  {
    Tailoff state {start, 0.0, 0.0};
    const double h {5.0 * tau / steps};
    for (int i {0}; i < steps; ++i)
    {
      state = Numerical::ODE::runge_kutta_4_step_state(rate, i * h, state, h);
    }
    return state;
  };
  const EngineOutput<double> running {engine_output(engine, start, 0.0)};
  const double burned {1.0 - std::exp(-5.0)};
  const Tailoff fine {after(200)};
  EXPECT_RELATIVE(fine.chamber_pressure, start * std::exp(-5.0), 1.0e-7);
  EXPECT_RELATIVE(fine.propellant, running.mass_flow * tau * burned, 1.0e-9);
  EXPECT_RELATIVE(fine.impulse, running.thrust * tau * burned, 1.0e-9);
  const auto error = [&](const int steps)
  {
    return std::abs(after(steps).chamber_pressure - start * std::exp(-5.0));
  };
  EXPECT_NEAR(std::log2(error(50) / error(100)), 4.0, 0.15);
}

TEST(FlightEngineTests, ACommandIsOffOrWithinTheThrottleRange)
{
  const FlightEngine<double> engine {make_flight_engine(methane_engine(34.34))};
  const double design {engine.design_chamber_pressure};
  EXPECT_EQ(commanded_chamber_pressure(engine, -1.0), 0.0);
  EXPECT_EQ(commanded_chamber_pressure(engine, 0.0), 0.0);
  EXPECT_EQ(commanded_chamber_pressure(engine, 1.0e-9), 0.4 * design);
  EXPECT_EQ(commanded_chamber_pressure(engine, 0.7), 0.7 * design);
  EXPECT_EQ(commanded_chamber_pressure(engine, infinity), 1.1 * design);
  EXPECT_TRUE(std::isnan(commanded_chamber_pressure(engine, nan_value)));
}

TEST(FlightEngineTests, ANotANumberPressureIsNotAThrust)
{
  const FlightEngine<double> engine {make_flight_engine(methane_engine(34.34))};
  EXPECT_TRUE(std::isnan(engine_output(engine, nan_value, 0.0).thrust));
  EXPECT_TRUE(std::isnan(engine_output(engine, nan_value, 0.0).mass_flow));
  EXPECT_TRUE(std::isnan(engine_output(engine, 3.0e7, nan_value).thrust));
  EXPECT_EQ(engine_output(engine, 0.0, nan_value).thrust, 0.0);
}

TEST(FlightEngineTests, WhatIsNotAnEngineIsRefused)
{
  using Parameters = FlightEngineParameters<double>;
  const auto refused = [](const auto& change)
  {
    Parameters parameters {methane_engine(34.34)};
    change(parameters);
    EXPECT_THROW(make_flight_engine(parameters), std::invalid_argument);
  };
  for (const double bad : {0.0, -1.0, nan_value, infinity})
  {
    refused([bad](Parameters& p) { p.design_chamber_pressure = bad; });
    refused([bad](Parameters& p) { p.throat_area = bad; });
    refused([bad](Parameters& p) { p.exit_area = bad; });
    refused([bad](Parameters& p) { p.characteristic_velocity = bad; });
    refused([bad](Parameters& p) { p.heat_capacity_ratio = bad; });
    refused([bad](Parameters& p) { p.thrust_coefficient_efficiency = bad; });
    refused([bad](Parameters& p) { p.maximum_throttle = bad; });
    refused([bad](Parameters& p) { p.throttle_time_constant = bad; });
    refused([bad](Parameters& p) { p.separation_criterion.coefficient = bad; });
  }
  for (const double bad : {-1.0, nan_value, infinity})
  {
    refused([bad](Parameters& p) { p.mixture_ratio = bad; });
    refused([bad](Parameters& p) { p.minimum_throttle = bad; });
    refused([bad](Parameters& p)
      { p.separation_criterion.mach_exponent = bad; });
  }
  refused([](Parameters& p) { p.exit_area = 0.99 * p.throat_area; });
  refused([](Parameters& p) { p.thrust_coefficient_efficiency = 1.0001; });
  // Less than half of the exit momentum.
  refused([](Parameters& p) { p.thrust_coefficient_efficiency = 0.5; });
  // Ten percent of ambient at every pressure: more than a normal shock.
  refused([](Parameters& p) { p.separation_criterion = {0.1, 0.0}; });
  EXPECT_NO_THROW(make_flight_engine(methane_engine(1.0)));
}

// ESTIMATE, section 6.6 of the note: no public document gives the area ratio,
// gamma or c* of the engine that flies today. Geometry, 349.6 s in vacuum and
// the 0.986 on c* are of the 2019 booster engine (report 2019-001b); 300 bar is
// a press figure; c* = 1851.5 m/s and gamma = 1.135 stand for an equilibrium of
// oxygen and methane at O/F 3.6 (Cantera 3.2.0, gri30, 300 bar). The throttle
// range, the lag and the 80:1 bell with the same efficiency are placeholders.
TEST(FlightEngineTests, EstimatedRaptorClassEngineAtTwoAreaRatios)
{
  const double throat_area {pi * std::pow(4.362 * 0.0254, 2)};
  const auto estimate = [throat_area](const double expansion_ratio)
  {
    FlightEngineParameters<double> parameters {
      methane_engine(expansion_ratio, 0.9662)};
    parameters.throat_area = throat_area;
    parameters.exit_area = expansion_ratio * throat_area;
    parameters.characteristic_velocity = 0.986 * 1851.5;
    return make_flight_engine(parameters);
  };
  const auto impulse = [](const EngineOutput<double>& output)
  {
    return output.thrust / (output.mass_flow * standard_gravity);
  };
  const FlightEngine<double> booster {estimate(34.34)};
  const FlightEngine<double> vacuum {estimate(80.0)};
  const EngineOutput<double> booster_in_vacuum {
    engine_output(booster, 3.0e7, 0.0)};
  const EngineOutput<double> booster_at_sea_level {
    engine_output(booster, 3.0e7, sea_level)};
  // The report's own number, which fixed the efficiency.
  EXPECT_NEAR(impulse(booster_in_vacuum), 349.6, 0.05);
  // Press figures that fixed nothing: 327 s at sea level, and 258 over 230
  // tonnes-force.
  EXPECT_NEAR(impulse(booster_at_sea_level), 327.0, 1.5);
  EXPECT_NEAR(
    engine_output(vacuum, 3.0e7, 0.0).thrust / booster_at_sea_level.thrust,
    258.0 / 230.0,
    0.01);
  // Full at sea level at both area ratios, the second only above 68 percent.
  EXPECT_FALSE(booster_at_sea_level.separated);
  EXPECT_FALSE(engine_output(vacuum, 3.0e7, sea_level).separated);
  EXPECT_TRUE(engine_output(vacuum, 0.67 * 3.0e7, sea_level).separated);
  EXPECT_FALSE(engine_output(vacuum, 0.69 * 3.0e7, sea_level).separated);
}

TEST(FlightEngineTests, SinglePrecisionAgreesInEveryRegime)
{
  const FlightEngine<double> engine {make_flight_engine(methane_engine(80.0))};
  FlightEngineParameters<float> parameters {
    3.0e7F, 0.0385F, 0.0385F * 80.0F, 1825.6F, 1.135F, 0.9662F, 3.6F, 0.4F,
    1.1F, 0.08F, SeparationCriterion<float>::stark()};
  const FlightEngine<float> single {make_flight_engine(parameters)};
  for (const float chamber_pressure :
    {1.2e5F, 1.7e5F, 1.9e5F, 2.0e6F, 1.9e7F, 3.0e7F})
  {
    const EngineOutput<double> expected {engine_output(
      engine, static_cast<double>(chamber_pressure), sea_level)};
    const EngineOutput<float> output {
      engine_output(single, chamber_pressure, 101325.0F)};
    EXPECT_RELATIVE(output.thrust, expected.thrust, 1.0e-5);
    EXPECT_RELATIVE(output.mass_flow, expected.mass_flow, 1.0e-5);
    EXPECT_EQ(output.separated, expected.separated);
  }
}

} // namespace LiquidRocketEngineNozzle
} // namespace GoogleUnitTests
