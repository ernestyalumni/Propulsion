//------------------------------------------------------------------------------
/// \file ThrustChamber_tests.cpp
/// \brief Injector, chamber and wall against the conservation laws they stand
///   for.
///
/// Derivation: documents/derivations/ThrustChamberAndInjector.md. The Rust twin
/// is tested with inverses, quadratures of the same formulas and shooting. The
/// routes here are others: the liquid as the limit of an incompressible gas,
/// Euler's equation along the isentrope, entropy instead of momentum for the
/// loss of the finite chamber, the divergence theorem for its volume, least
/// energy for the wall, and a simulated engine that is given the finished
/// hardware and has to find the design point by itself.
//------------------------------------------------------------------------------
#include "Propulsion/LiquidRocketEngine/ThrustChamber/Bisection.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/ChamberDesign.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/ChamberGeometry.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/CoaxialElement.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/FiniteContraction.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/ImpingingJets.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/MaterialStrength.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/Orifice.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/SwirlElement.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/WallStress.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace Propulsion::LiquidRocketEngine::ThrustChamber;

using Propulsion::SolidRocketMotor::area_ratio_at_mach;
using Propulsion::SolidRocketMotor::critical_pressure_ratio;
using Propulsion::SolidRocketMotor::flow_function;
using Propulsion::SolidRocketMotor::forward_restriction_mass_flow;

namespace GoogleUnitTests
{
namespace LiquidRocketEngineThrustChamber
{

constexpr double pi {std::numbers::pi};
constexpr double degree {pi / 180.0};
constexpr double inch {0.0254};
constexpr double pound_per_square_inch {6894.757293168};
constexpr double nan_value {std::numeric_limits<double>::quiet_NaN()};
constexpr double infinity {std::numeric_limits<double>::infinity()};
constexpr std::array<double, 5> heat_capacity_ratios {
  1.1, 1.14, 1.2, 1.4, 5.0 / 3.0};

#define EXPECT_RELATIVE(computed, expected, tolerance) \
  EXPECT_NEAR(computed, expected, (tolerance) * std::abs(expected))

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

/// Where a function with a single peak has it, by golden section.
double location_of_peak(
  const std::function<double(double)>& f,
  double lower,
  double upper)
{
  const double section {(std::sqrt(5.0) - 1.0) / 2.0};
  double left {upper - section * (upper - lower)};
  double right {lower + section * (upper - lower)};
  for (int i {0}; i < 90; ++i)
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

/// Root of a function that changes sign once in the bracket, by the method of
/// false position with halving (Illinois).
double root_between(
  const std::function<double(double)>& f,
  double a,
  double b)
{
  double fa {f(a)};
  double fb {f(b)};
  EXPECT_LE(fa * fb, 0.0);
  for (int i {0}; i < 200 && fb != 0.0 && a != b; ++i)
  {
    const double c {b - fb * (b - a) / (fb - fa)};
    const double fc {f(c)};
    if (fc * fb <= 0.0)
    {
      a = b;
      fa = fb;
    }
    else
    {
      fa /= 2.0;
    }
    const bool settled {std::abs(c - b) <= 1.0e-15 * std::abs(c)};
    b = c;
    fb = fc;
    if (settled)
    {
      break;
    }
  }
  return b;
}

/// A hot gas in a manifold: 700 K, 25 g/mol.
CombustionProducts<double> manifold_gas(const double gamma)
{
  return CombustionProducts<double> {700.0, 0.025, gamma};
}

//------------------------------------------------------------------------------
// Orifices
//------------------------------------------------------------------------------

/// Speed and flux behind an expansion from rest, by integrating Euler's
/// equation v dv = -dp / rho along the isentrope p / rho^gamma = const.
struct EulerJet
{
  double velocity;
  double mass_flux;
};

EulerJet expand(
  const CombustionProducts<double>& gas,
  const double from,
  const double to)
{
  const double rest_density {gas.density_at(from)};
  const auto density = [&](const double p)
  {
    return rest_density * std::pow(p / from, 1.0 / gas.heat_capacity_ratio());
  };
  const double velocity {std::sqrt(2.0 * simpson(
    [&](const double p)
    {
      return 1.0 / density(p);
    },
    to,
    from,
    400))};
  return EulerJet {velocity, density(to) * velocity};
}

TEST(ThrustChamberOrifice, GasFlowIsEulersEquationAlongAnIsentrope)
{
  const double manifold {3.6e7};
  for (const double gamma : heat_capacity_ratios)
  {
    const CombustionProducts<double> gas {manifold_gas(gamma)};
    const InjectedFluid<double> fluid {gas};
    for (const double ratio : {0.62, 0.7, 0.85, 0.95, 0.99})
    {
      const double face {ratio * manifold};
      const EulerJet jet {expand(gas, manifold, face)};
      EXPECT_RELATIVE(
        fluid.mass_flux(1.0, manifold, face),
        jet.mass_flux,
        1e-10);
      EXPECT_RELATIVE(
        fluid.jet_velocity(1.0, manifold, face),
        jet.velocity,
        1e-10);
    }
    // The most that any back pressure draws is the choked flux, and every lower
    // back pressure draws it too.
    const double critical {location_of_peak(
      [&](const double face)
      {
        return expand(gas, manifold, face).mass_flux;
      },
      0.3 * manifold,
      0.9 * manifold)};
    EXPECT_RELATIVE(critical, critical_pressure_ratio(gamma) * manifold, 1e-6);
    const double choked {expand(gas, manifold, critical).mass_flux};
    for (const double ratio : {0.0, 0.1, 0.45, critical_pressure_ratio(gamma)})
    {
      EXPECT_RELATIVE(
        fluid.mass_flux(0.8, manifold, ratio * manifold),
        0.8 * choked,
        1e-9);
    }
  }
}

TEST(ThrustChamberOrifice, LiquidIsTheGasOfInfiniteHeatCapacityRatio)
{
  // As gamma grows without bound, p / rho^gamma = const becomes rho = const and
  // a hole never chokes. Every formula for the gas must then become the one for
  // the liquid, with an error of order 1 / gamma. The speed does so without
  // losses only: heat from friction still makes such a gas lighter.
  const double manifold {1.2e7};
  const double coefficient {0.83};
  std::array<double, 4> previous {1.0, 1.0, 1.0, 1.0};
  for (const double gamma : {1.0e3, 1.0e4, 1.0e5})
  {
    const CombustionProducts<double> gas {manifold_gas(gamma)};
    const InjectedFluid<double> compressible {gas};
    const InjectedFluid<double> liquid {
      IncompressibleLiquid<double> {gas.density_at(manifold)}};
    const double face {0.7 * manifold};
    const double flux {liquid.mass_flux(coefficient, manifold, face)};
    const double stiffness {stiffness_ratio(manifold - face, face)};
    const std::array<double, 4> errors {
      compressible.mass_flux(coefficient, manifold, face) / flux - 1.0,
      compressible.manifold_pressure(coefficient, flux, face) / manifold - 1.0,
      compressible.jet_velocity(1.0, manifold, face) /
        liquid.jet_velocity(1.0, manifold, face) - 1.0,
      compressible.flow_sensitivity(stiffness) /
        liquid.flow_sensitivity(stiffness) - 1.0};
    for (std::size_t i {0}; i < errors.size(); ++i)
    {
      EXPECT_LT(std::abs(errors[i]), 5.0 / gamma) << "formula " << i;
      if (gamma > 1.0e3)
      {
        EXPECT_NEAR(errors[i] / previous[i], 0.1, 0.02) << "formula " << i;
      }
    }
    previous = errors;
  }
}

TEST(ThrustChamberOrifice, LiquidJetCarriesTheFlowWorkThatIsNotDissipated)
{
  const IncompressibleLiquid<double> oxygen {1140.0};
  const InjectedFluid<double> fluid {oxygen};
  for (const double coefficient : {0.61, 0.767, 0.913, 1.0})
  {
    const double drop {1.3e6};
    const double flux {fluid.mass_flux(coefficient, 7.3e6, 6.0e6)};
    const double velocity {fluid.jet_velocity(coefficient, 7.3e6, 6.0e6)};
    EXPECT_RELATIVE(flux, oxygen.density() * velocity, 1e-15);
    // Per kg: the pump pays drop / rho, the jet keeps v^2 / 2, the entrance
    // dissipates (K - 1) v^2 / 2.
    const double loss {loss_coefficient(coefficient)};
    EXPECT_GE(loss, 1.0);
    EXPECT_RELATIVE(
      velocity * velocity / 2.0 + (loss - 1.0) * velocity * velocity / 2.0,
      drop / oxygen.density(),
      1e-14);
    EXPECT_RELATIVE(discharge_coefficient_from_loss(loss), coefficient, 1e-15);
    EXPECT_RELATIVE(
      fluid.manifold_pressure(coefficient, flux, 6.0e6),
      7.3e6,
      1e-15);
  }
}

TEST(ThrustChamberOrifice, ManifoldPressureIsTheOneThatDrivesTheFlow)
{
  const double coefficient {0.8};
  for (const double gamma : heat_capacity_ratios)
  {
    const InjectedFluid<double> fluid {manifold_gas(gamma)};
    for (const double flux : {200.0, 4.0e3, 1.5e4, 6.0e4, 3.0e5})
    {
      const double face {2.0e7};
      const double manifold {fluid.manifold_pressure(coefficient, flux, face)};
      // Found again by searching the forward law alone.
      const double searched {root_between(
        [&](const double p)
        {
          return fluid.mass_flux(coefficient, p, face) - flux;
        },
        face,
        2.0 * manifold)};
      EXPECT_RELATIVE(manifold, searched, 1e-11);
      EXPECT_GT(manifold, face);
    }
    // Without any back pressure the hole is choked and pressure is
    // proportional to flow.
    const double vacuum {fluid.manifold_pressure(coefficient, 1.0e4, 0.0)};
    EXPECT_RELATIVE(
      fluid.manifold_pressure(coefficient, 3.0e4, 0.0),
      3.0 * vacuum,
      1e-15);
    EXPECT_RELATIVE(
      fluid.mass_flux(coefficient, vacuum, 0.0),
      1.0e4,
      1e-15);
    EXPECT_EQ(fluid.manifold_pressure(coefficient, 0.0, 2.0e7), 2.0e7);
  }
}

TEST(ThrustChamberOrifice, InverseIsContinuousWhereTheHoleChokes)
{
  for (const double gamma : heat_capacity_ratios)
  {
    const InjectedFluid<double> fluid {manifold_gas(gamma)};
    const double flux {2.0e4};
    const double choked {fluid.manifold_pressure(0.9, flux, 0.0)};
    const double face {choked * critical_pressure_ratio(gamma)};
    // Subsonic just above, choked just below. The slope is continuous as well:
    // a relative step h in the face pressure changes the result by order h^2.
    const double above {fluid.manifold_pressure(0.9, flux, face * 1.0001)};
    const double below {fluid.manifold_pressure(0.9, flux, face * 0.9999)};
    EXPECT_RELATIVE(below, choked, 1e-15);
    EXPECT_GT(above, choked * (1.0 - 1e-14));
    EXPECT_LT(above, choked * (1.0 + 1e-7));
  }
}

TEST(ThrustChamberOrifice, GasJetSettlesAtTheStaticTemperatureOfItsSpeed)
{
  // Fixed point of T = T_m - v^2 / (2 c_p), rho = p_f / (R T), v = g / rho,
  // which knows nothing of the quadratic behind the closed form.
  for (const double gamma : heat_capacity_ratios)
  {
    const CombustionProducts<double> gas {manifold_gas(gamma)};
    const InjectedFluid<double> fluid {gas};
    for (const double coefficient : {0.6, 0.85, 1.0})
    {
      const double manifold {3.45e7};
      const double face {3.0e7};
      const double flux {fluid.mass_flux(coefficient, manifold, face)};
      double velocity {0.0};
      for (int i {0}; i < 200; ++i)
      {
        const double temperature {gas.stagnation_temperature() -
          velocity * velocity /
            (2.0 * gas.specific_heat_at_constant_pressure())};
        velocity = flux * gas.specific_gas_constant() * temperature / face;
      }
      EXPECT_RELATIVE(
        fluid.jet_velocity(coefficient, manifold, face),
        velocity,
        1e-13);
      // At a given pressure ratio the speed does not depend on the pressure.
      EXPECT_RELATIVE(
        fluid.jet_velocity(coefficient, manifold / 7.0, face / 7.0),
        velocity,
        1e-13);
    }
    EXPECT_THROW(
      fluid.jet_velocity(
        1.0,
        1.0e7,
        1.0e7 * critical_pressure_ratio(gamma) * (1.0 - 1e-9)),
      std::invalid_argument);
    EXPECT_NO_THROW(
      fluid.jet_velocity(
        1.0,
        1.0e7,
        1.0e7 * critical_pressure_ratio(gamma) * (1.0 + 1e-9)));
  }
}

TEST(ThrustChamberOrifice, SensitivityIsTheSlopeOfTheFlow)
{
  std::vector<InjectedFluid<double>> fluids {
    IncompressibleLiquid<double> {420.0}};
  for (const double gamma : heat_capacity_ratios)
  {
    fluids.push_back(manifold_gas(gamma));
  }
  for (const InjectedFluid<double>& fluid : fluids)
  {
    for (const double stiffness : {0.05, 0.2, 0.4, 0.65, 2.5})
    {
      const double face {1.0e7};
      const double manifold {(1.0 + stiffness) * face};
      const auto logarithm = [&](const double step)
      {
        return std::log(fluid.mass_flux(0.8, manifold, face * std::exp(step)));
      };
      // Richardson extrapolation of the central difference.
      const auto slope = [&](const double h)
      {
        return (logarithm(h) - logarithm(-h)) / (2.0 * h);
      };
      const double extrapolated {
        (4.0 * slope(2.5e-4) - slope(5.0e-4)) / 3.0};
      EXPECT_NEAR(fluid.flow_sensitivity(stiffness), extrapolated, 5e-7)
        << "stiffness " << stiffness;
    }
  }
}

TEST(ThrustChamberOrifice, NothingFlowsAgainstThePressure)
{
  for (const InjectedFluid<double>& fluid : {
    InjectedFluid<double> {IncompressibleLiquid<double> {810.0}},
    InjectedFluid<double> {manifold_gas(1.2)}})
  {
    EXPECT_EQ(fluid.mass_flux(0.8, 5.0e6, 5.0e6), 0.0);
    EXPECT_EQ(fluid.mass_flux(0.8, 4.0e6, 5.0e6), 0.0);
    EXPECT_EQ(fluid.jet_velocity(0.8, 5.0e6, 5.0e6), 0.0);
  }
}

TEST(ThrustChamberOrifice, NanIsNotTakenForRest)
{
  // A simulation that has gone wrong must not look like a closed valve.
  for (const InjectedFluid<double>& fluid : {
    InjectedFluid<double> {IncompressibleLiquid<double> {810.0}},
    InjectedFluid<double> {manifold_gas(1.2)}})
  {
    EXPECT_TRUE(std::isnan(fluid.mass_flux(0.8, nan_value, 5.0e6)));
    EXPECT_TRUE(std::isnan(fluid.mass_flux(0.8, 5.0e6, nan_value)));
    EXPECT_TRUE(std::isnan(fluid.flow_sensitivity(nan_value)));
  }
}

TEST(ThrustChamberOrifice, HoleCountIsTheNearestOneInArea)
{
  const OrificePattern<double> pattern {0.8, 1.7e-3, 3};
  const auto area_of = [&](const std::size_t elements)
  {
    return static_cast<double>(3 * elements) * pi / 4.0 * 1.7e-3 * 1.7e-3;
  };
  for (const double area : {4.1e-6, 1.0e-5, 3.3e-5, 7.77e-5, 4.0e-4})
  {
    std::size_t nearest {1};
    for (std::size_t elements {1}; elements <= 100; ++elements)
    {
      if (std::abs(area_of(elements) - area) <
        std::abs(area_of(nearest) - area))
      {
        nearest = elements;
      }
    }
    const OrificeGroup<double> group {
      OrificeGroup<double>::for_area(area, pattern)};
    EXPECT_EQ(group.count(), 3 * nearest) << "area " << area;
    EXPECT_RELATIVE(group.total_area(), area, 1e-15);
    EXPECT_EQ(group.discharge_coefficient(), 0.8);
    // The flow of the whole group, one hole at a time.
    const InjectedFluid<double> fluid {IncompressibleLiquid<double> {1000.0}};
    const OrificeGroup<double> one_hole {1, group.diameter(), 0.8};
    EXPECT_RELATIVE(
      group.mass_flow(fluid, 6.0e6, 5.0e6),
      static_cast<double>(group.count()) *
        one_hole.mass_flow(fluid, 6.0e6, 5.0e6),
      1e-14);
    EXPECT_RELATIVE(
      group.manifold_pressure(
        fluid,
        group.mass_flow(fluid, 6.0e6, 5.0e6),
        5.0e6),
      6.0e6,
      1e-14);
  }
}

TEST(ThrustChamberOrifice, RefusesWhatIsNoHole)
{
  for (const double bad : {0.0, -1.0, nan_value, infinity})
  {
    EXPECT_THROW(IncompressibleLiquid<double> {bad}, std::invalid_argument);
    EXPECT_THROW((OrificePattern<double> {0.8, bad, 1}), std::invalid_argument);
    EXPECT_THROW(
      (OrificeGroup<double> {4, bad, 0.8}),
      std::invalid_argument);
    EXPECT_THROW(
      OrificeGroup<double>::for_area(
        bad,
        OrificePattern<double> {0.8, 1e-3, 1}),
      std::invalid_argument);
  }
  for (const double bad : {0.0, -0.8, 1.0000001, nan_value})
  {
    EXPECT_THROW(
      (OrificePattern<double> {bad, 1e-3, 1}),
      std::invalid_argument);
    EXPECT_THROW((OrificeGroup<double> {4, 1e-3, bad}), std::invalid_argument);
  }
  for (const std::size_t bad : {std::size_t {0}, maximum_orifice_count + 1})
  {
    EXPECT_THROW(
      (OrificePattern<double> {0.8, 1e-3, bad}),
      std::invalid_argument);
  }
  EXPECT_THROW((OrificeGroup<double> {0, 1e-3, 0.8}), std::invalid_argument);
  EXPECT_THROW(
    (OrificeGroup<double> {maximum_orifice_count + 1, 1e-3, 0.8}),
    std::invalid_argument);
  // The ends of the ranges are allowed.
  EXPECT_NO_THROW((OrificeGroup<double> {maximum_orifice_count, 1e-3, 1.0}));
  const OrificePattern<double> most {1.0, 1e-3, maximum_orifice_count};
  EXPECT_EQ(
    OrificeGroup<double>::for_area(0.25e-6 * pi * 1e6, most).count(),
    maximum_orifice_count);
  // 2 mm written as 2 m passes half a square metre per hole; 2 mm meant as
  // 2 micrometres needs a hundred million of them.
  // The last one asks for more holes than a std::size_t can count.
  for (const double diameter : {2.0, 2.0e-6, 1.0e-150})
  {
    EXPECT_THROW(
      OrificeGroup<double>::for_area(
        3e-4,
        OrificePattern<double> {0.8, diameter, 1}),
      std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// Impinging jets
//------------------------------------------------------------------------------

TEST(ThrustChamberImpingingJets, MomentumAddsLikeComplexNumbers)
{
  // The plane of the jets as the complex plane, the chamber axis real.
  const Jet<double> oxidizer {0.31, 28.0, 32.0 * degree};
  const Jet<double> fuel {0.14, 37.0, 25.0 * degree};
  const std::complex<double> oxidizer_velocity {
    std::polar(oxidizer.velocity(), oxidizer.inclination())};
  const std::complex<double> fuel_velocity {
    std::polar(fuel.velocity(), -fuel.inclination())};
  const std::complex<double> momentum {
    oxidizer.mass_flow() * oxidizer_velocity +
      fuel.mass_flow() * fuel_velocity};
  const JetResultant<double> spray {impinge(oxidizer, fuel)};
  EXPECT_RELATIVE(spray.axial_momentum, momentum.real(), 1e-15);
  EXPECT_RELATIVE(spray.transverse_momentum, momentum.imag(), 1e-14);
  EXPECT_RELATIVE(spray.deflection, std::arg(momentum), 1e-14);
  const std::complex<double> mean {momentum / 0.45};
  EXPECT_RELATIVE(spray.mean_velocity, std::abs(mean), 1e-15);
  // What is lost is the kinetic power seen from the centre of mass.
  EXPECT_RELATIVE(
    spray.kinetic_power_lost,
    (0.31 * std::norm(oxidizer_velocity - mean) +
      0.14 * std::norm(fuel_velocity - mean)) / 2.0,
    1e-14);
  EXPECT_RELATIVE(oxidizer.momentum(), 0.31 * 28.0, 1e-15);
}

TEST(ThrustChamberImpingingJets, LossDoesNotDependOnTheObserver)
{
  // Seen from a frame that moves along the axis, both jets have another speed
  // and another angle, but the impact is the same.
  const Jet<double> oxidizer {0.31, 28.0, 32.0 * degree};
  const Jet<double> fuel {0.14, 37.0, 25.0 * degree};
  const auto seen_from = [](const Jet<double>& jet, const double speed)
  {
    const std::complex<double> velocity {
      std::polar(jet.velocity(), jet.inclination()) - speed};
    return Jet<double> {
      jet.mass_flow(),
      std::abs(velocity),
      std::arg(velocity)};
  };
  const double loss {impinge(oxidizer, fuel).kinetic_power_lost};
  for (const double speed : {-50.0, -3.0, 10.0, 20.0})
  {
    EXPECT_RELATIVE(
      impinge(seen_from(oxidizer, speed), seen_from(fuel, speed))
        .kinetic_power_lost,
      loss,
      1e-13);
  }
  // Two jets of equal velocity flow side by side and lose nothing.
  EXPECT_NEAR(
    impinge(Jet<double> {0.2, 30.0, 0.0}, Jet<double> {0.7, 30.0, 0.0})
      .kinetic_power_lost,
    0.0,
    1e-25);
}

TEST(ThrustChamberImpingingJets, AxialSprayIsATriangleOfMomenta)
{
  for (const double included : {10.0, 60.0, 90.0, 120.0})
  {
    for (const double ratio : {0.6, 1.0, 1.7})
    {
      const double oxidizer {12.0 * ratio};
      const double fuel {12.0};
      const auto [oxidizer_angle, fuel_angle] = axial_impingement_angles(
        oxidizer,
        fuel,
        included * degree);
      EXPECT_RELATIVE(oxidizer_angle + fuel_angle, included * degree, 1e-14);
      // Law of sines, then law of cosines for the resultant.
      EXPECT_RELATIVE(
        std::sin(fuel_angle) / oxidizer,
        std::sin(oxidizer_angle) / fuel,
        1e-13);
      const JetResultant<double> spray {impinge(
        Jet<double> {oxidizer / 30.0, 30.0, oxidizer_angle},
        Jet<double> {fuel / 45.0, 45.0, fuel_angle})};
      EXPECT_NEAR(spray.deflection, 0.0, 1e-14);
      EXPECT_RELATIVE(
        spray.axial_momentum * spray.axial_momentum,
        oxidizer * oxidizer + fuel * fuel +
          2.0 * oxidizer * fuel * std::cos(included * degree),
        1e-13);
    }
  }
}

TEST(ThrustChamberImpingingJets, SuttonProblemEight)
{
  // Sutton 9e, chapter 8, problem 8: 250 lbf at 218 s, mixture ratio 1.2, four
  // pairs of jets at 60 degrees. The angles printed there are right.
  const double pound {0.45359237};
  const double cubic_foot {0.028316846592};
  const double flow {250.0 / 218.0 * pound};
  const double oxidizer_flow {flow * 1.2 / 2.2};
  const double fuel_flow {flow / 2.2};
  const double face {300.0 * pound_per_square_inch};
  const InjectedFluid<double> oxygen {
    IncompressibleLiquid<double> {71.0 * pound / cubic_foot}};
  const InjectedFluid<double> alcohol {
    IncompressibleLiquid<double> {51.0 * pound / cubic_foot}};
  const double oxygen_manifold {380.0 * pound_per_square_inch};
  const double alcohol_manifold {400.0 * pound_per_square_inch};
  const auto [oxidizer_angle, fuel_angle] = axial_impingement_angles(
    oxidizer_flow * oxygen.jet_velocity(0.87, oxygen_manifold, face),
    fuel_flow * alcohol.jet_velocity(0.91, alcohol_manifold, face),
    60.0 * degree);
  EXPECT_NEAR(oxidizer_angle / degree, 32.3, 0.05);
  EXPECT_NEAR(fuel_angle / degree, 27.7, 0.05);
  // The holes come out sqrt(10) times the printed 0.0214 and 0.0197 in.
  const auto hole = [](const double area)
  {
    return std::sqrt(area / pi) / inch;
  };
  EXPECT_NEAR(
    hole(oxidizer_flow / oxygen.mass_flux(0.87, oxygen_manifold, face)),
    0.0674,
    5e-5);
  EXPECT_NEAR(
    hole(fuel_flow / alcohol.mass_flux(0.91, alcohol_manifold, face)),
    0.0618,
    5e-5);
}

TEST(ThrustChamberImpingingJets, RefusesWhatIsNoJet)
{
  for (const double bad : {0.0, -1.0, nan_value, infinity})
  {
    EXPECT_THROW((Jet<double> {bad, 30.0, 0.3}), std::invalid_argument);
    EXPECT_THROW((Jet<double> {0.1, bad, 0.3}), std::invalid_argument);
    EXPECT_THROW(
      axial_impingement_angles(bad, 1.0, 1.0),
      std::invalid_argument);
    EXPECT_THROW(
      axial_impingement_angles(1.0, bad, 1.0),
      std::invalid_argument);
  }
  for (const double bad : {-0.1, pi / 2.0, 30.0, nan_value})
  {
    EXPECT_THROW((Jet<double> {0.1, 30.0, bad}), std::invalid_argument);
  }
  for (const double bad : {0.0, pi, 60.0, nan_value})
  {
    EXPECT_THROW(
      axial_impingement_angles(1.0, 1.0, bad),
      std::invalid_argument);
  }
  // At 150 degrees the weak jet would have to point back at the injector,
  // whichever it is. Two equal ones may meet at almost any angle.
  EXPECT_THROW(
    axial_impingement_angles(1.0, 4.0, 150.0 * degree),
    std::invalid_argument);
  EXPECT_THROW(
    axial_impingement_angles(4.0, 1.0, 150.0 * degree),
    std::invalid_argument);
  EXPECT_NO_THROW(axial_impingement_angles(4.0, 4.0, 179.0 * degree));
}

//------------------------------------------------------------------------------
// Coaxial element
//------------------------------------------------------------------------------

TEST(ThrustChamberCoaxialElement, AreasAreTheOnesItWasMadeFor)
{
  for (const double annulus : {2.0e-5, 1.0e-7, 1.0e-15})
  {
    const CoaxialElement<double> element {
      CoaxialElement<double>::from_areas(8.0e-6, 4.0e-4, annulus)};
    EXPECT_RELATIVE(element.post_area(), 8.0e-6, 1e-15);
    // Holds for a gap of a few picometres too, which is why the gap is stored.
    EXPECT_RELATIVE(element.annulus_area(), annulus, 1e-14);
    EXPECT_NEAR(
      element.post_outer_radius() - element.post_inner_radius(),
      4.0e-4,
      1e-18);
  }
  const CoaxialElement<double> element {1.0, 2.0, 1.0};
  EXPECT_RELATIVE(element.annulus_area(), 5.0 * pi, 1e-15);
}

TEST(ThrustChamberCoaxialElement, RefusesWhatIsNoElement)
{
  using Element = CoaxialElement<double>;
  EXPECT_THROW((Element {2.0, 1.0, 1.0}), std::invalid_argument);
  EXPECT_THROW((Element {1.0, 1.0, 1.0}), std::invalid_argument);
  for (const double bad : {0.0, -1.0, nan_value, infinity})
  {
    EXPECT_THROW((Element {bad, 2.0, 1.0}), std::invalid_argument);
    EXPECT_THROW((Element {1.0, bad, 1.0}), std::invalid_argument);
    EXPECT_THROW((Element {1.0, 2.0, bad}), std::invalid_argument);
    EXPECT_THROW(Element::from_areas(bad, 1.0, 1.0), std::invalid_argument);
    EXPECT_THROW(Element::from_areas(1.0, bad, 1.0), std::invalid_argument);
    EXPECT_THROW(Element::from_areas(1.0, 1.0, bad), std::invalid_argument);
  }
}

TEST(ThrustChamberCoaxialElement, MomentumFluxIsMomentumFlowOverArea)
{
  const CoaxialElement<double> element {1.6e-3, 2.1e-3, 0.5e-3};
  const double gas_density {9.0};
  const double gas_speed {330.0};
  const double liquid_density {1140.0};
  const double liquid_speed {30.0};
  const Jet<double> gas {
    gas_density * gas_speed * element.annulus_area(),
    gas_speed,
    0.0};
  const Jet<double> liquid {
    liquid_density * liquid_speed * element.post_area(),
    liquid_speed,
    0.0};
  EXPECT_RELATIVE(
    momentum_flux_ratio(gas_density, gas_speed, liquid_density, liquid_speed),
    (gas.momentum() / element.annulus_area()) /
      (liquid.momentum() / element.post_area()),
    1e-14);
}

//------------------------------------------------------------------------------
// Swirl element
//------------------------------------------------------------------------------

/// Bernoulli for the film at a section of wall radius 1, in units of the
/// nozzle radius and of V: what is left of the total head.
double head_left(
  const double core_radius,
  const double wall_radius,
  const double flow,
  const double circulation)
{
  const double axial {
    flow / (wall_radius * wall_radius - core_radius * core_radius)};
  const double swirl {circulation / core_radius};
  return 1.0 - axial * axial - swirl * swirl;
}

TEST(ThrustChamberSwirlElement, FilmPassesFromSlowToFastInTheNozzle)
{
  for (const double characteristic : {0.05, 0.5, 2.0, 5.0, 40.0})
  {
    const double filling {filling_coefficient(characteristic)};
    const double discharge {swirl_discharge_coefficient(filling)};
    // Speeds over V, lengths over the nozzle radius.
    const double circulation {discharge * characteristic};
    const double core {std::sqrt(1.0 - filling)};
    // The head left for the walls peaks at the core radius of the solution and
    // is zero there: the two films that one flow allows in a wide section, a
    // slow and a fast one, have become one.
    const double peak {location_of_peak(
      [&](const double r)
      {
        return head_left(r, 1.0, discharge, circulation);
      },
      0.5 * core,
      1.0 - (1.0 - core) / 4.0)};
    EXPECT_RELATIVE(peak, core, 2e-7);
    EXPECT_NEAR(
      head_left(core, 1.0, discharge, circulation),
      0.0,
      2e-13);
    // Where the wall is 1 percent wider, before and behind the nozzle, there
    // are two films, one on each side.
    EXPECT_GT(head_left(core * 1.002, 1.01, discharge, circulation), 0.0);
    EXPECT_LT(
      head_left(circulation, 1.01, discharge, circulation),
      0.0);
  }
}

TEST(ThrustChamberSwirlElement, ClosedFormsAtHalfFilling)
{
  // phi = 1/2 by hand: A_g = 2, mu = 1 / (2 sqrt 3) and
  // cos alpha = (2 - ln 2) / sqrt 3.
  EXPECT_RELATIVE(filling_coefficient(2.0), 0.5, 1e-15);
  EXPECT_RELATIVE(geometric_characteristic(0.5), 2.0, 1e-15);
  EXPECT_RELATIVE(
    swirl_discharge_coefficient(0.5),
    1.0 / (2.0 * std::sqrt(3.0)),
    1e-15);
  EXPECT_RELATIVE(
    std::cos(spray_half_angle(0.5)),
    (2.0 - std::log(2.0)) / std::sqrt(3.0),
    1e-15);
  // Without swirl a plain hole: full, no loss, no cone.
  EXPECT_EQ(filling_coefficient(0.0), 1.0);
  EXPECT_EQ(swirl_discharge_coefficient(1.0), 1.0);
  EXPECT_EQ(spray_half_angle(1.0), 0.0);
}

TEST(ThrustChamberSwirlElement, SprayAngleOfAVeryThinFilm)
{
  // cos alpha = (3/2) sqrt(phi / 2) (1 + phi / 36 + O(phi^2)): the brace is
  // 1 + (1 - phi)(1/2 + phi / 6 + ...) = 3/2 - phi / 3 + ... and the root
  // sqrt(phi / 2) (1 + phi / 4 + ...).
  // The last film is so thin that 1 - phi rounds to 1.
  for (const double filling : {1e-3, 1e-6, 1e-9, 1e-12, 1e-15, 1e-17})
  {
    const double cosine {
      1.5 * std::sqrt(filling / 2.0) * (1.0 + filling / 36.0)};
    // The bracket phi + (1 - phi) ln(1 - phi) = phi^2 / 2 keeps the rounding
    // error of phi, which leaves eps / sqrt(phi) in the angle.
    EXPECT_NEAR(
      spray_half_angle(filling),
      std::acos(cosine),
      filling * filling * cosine + 4e-16 / std::sqrt(filling))
      << "filling " << filling;
  }
}

TEST(ThrustChamberSwirlElement, FlowObeysBernoulliAtTheCoreAndContinuity)
{
  const SwirlElement<double> element {3.0e-3, 7.0e-3, 2.4e-5};
  const IncompressibleLiquid<double> liquid {810.0};
  const double drop {8.0e5};
  const SwirlFlow<double> film {element.flow(liquid, drop)};
  EXPECT_RELATIVE(
    element.geometric_characteristic(),
    pi * 3.0e-3 * 7.0e-3 / 2.4e-5,
    1e-15);
  EXPECT_RELATIVE(
    film.axial_velocity * film.axial_velocity +
      film.core_swirl_velocity * film.core_swirl_velocity,
    2.0 * drop / 810.0,
    1e-14);
  EXPECT_RELATIVE(film.gas_core_radius + film.film_thickness, 3.0e-3, 1e-15);
  EXPECT_RELATIVE(
    film.mass_flow,
    810.0 * film.axial_velocity * pi * film.film_thickness *
      (3.0e-3 + film.gas_core_radius),
    1e-14);
  // Angular momentum from the inlets to the core.
  EXPECT_RELATIVE(
    film.core_swirl_velocity * film.gas_core_radius,
    film.mass_flow / 810.0 / 2.4e-5 * 7.0e-3,
    1e-13);
  EXPECT_RELATIVE(
    swirl_nozzle_radius(
      film.mass_flow,
      liquid,
      drop,
      element.geometric_characteristic()),
    3.0e-3,
    1e-14);
  EXPECT_EQ(film.filling_coefficient, filling_coefficient(
    element.geometric_characteristic()));
  EXPECT_EQ(film.spray_half_angle, spray_half_angle(film.filling_coefficient));
  for (const double no_drop : {0.0, -8.0e5})
  {
    const SwirlFlow<double> rest {element.flow(liquid, no_drop)};
    EXPECT_EQ(rest.mass_flow, 0.0);
    EXPECT_EQ(rest.axial_velocity, 0.0);
    EXPECT_EQ(rest.core_swirl_velocity, 0.0);
  }
}

TEST(ThrustChamberSwirlElement, NanIsNotTakenForRest)
{
  const SwirlFlow<double> flow {SwirlElement<double> {1e-3, 3e-3, 4e-6}.flow(
    IncompressibleLiquid<double> {1000.0},
    nan_value)};
  EXPECT_TRUE(std::isnan(flow.mass_flow));
  EXPECT_TRUE(std::isnan(flow.axial_velocity));
  EXPECT_TRUE(std::isnan(flow.core_swirl_velocity));
  EXPECT_TRUE(std::isnan(spray_half_angle(nan_value)));
  EXPECT_TRUE(std::isnan(filling_coefficient(nan_value)));
  EXPECT_TRUE(std::isnan(filling_coefficient(-1.0)));
  EXPECT_EQ(filling_coefficient(0.0), 1.0);
}

TEST(ThrustChamberSwirlElement, RefusesWhatIsNoElement)
{
  const IncompressibleLiquid<double> liquid {810.0};
  for (const double bad : {0.0, -1.0, nan_value, infinity})
  {
    EXPECT_THROW((SwirlElement<double> {bad, 1.0, 1.0}), std::invalid_argument);
    EXPECT_THROW((SwirlElement<double> {1.0, bad, 1.0}), std::invalid_argument);
    EXPECT_THROW((SwirlElement<double> {1.0, 1.0, bad}), std::invalid_argument);
    EXPECT_THROW(
      swirl_nozzle_radius(bad, liquid, 1.0e5, 2.0),
      std::invalid_argument);
    EXPECT_THROW(
      swirl_nozzle_radius(0.1, liquid, bad, 2.0),
      std::invalid_argument);
    EXPECT_THROW(
      swirl_nozzle_radius(0.1, liquid, 1.0e5, bad),
      std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// Chamber geometry
//------------------------------------------------------------------------------

TEST(ThrustChamberGeometry, VolumeByTheDivergenceTheorem)
{
  for (const double contraction : {1.05, 2.0, 4.0, 9.0})
  {
    for (const double angle : {15.0, 30.0, 45.0, 80.0})
    {
      const ChamberGeometry<double> chamber {
        5.0e-3,
        contraction,
        angle * degree,
        0.21};
      const double throat {chamber.throat_radius()};
      const double radius {chamber.chamber_radius()};
      EXPECT_RELATIVE(pi * throat * throat, 5.0e-3, 1e-15);
      EXPECT_RELATIVE(pi * radius * radius, chamber.chamber_area(), 1e-14);
      // V = (1/3) of the surface integral of x . n dA, about the apex of the
      // cone: the conical wall runs through the apex and adds nothing.
      const double tangent {std::tan(angle * degree)};
      const double volume {(
        chamber.chamber_area() * (0.21 + radius / tangent) +
          2.0 * pi * radius * 0.21 * radius -
          chamber.throat_area() * throat / tangent) / 3.0};
      EXPECT_RELATIVE(chamber.volume(), volume, 1e-13);
      EXPECT_RELATIVE(
        chamber.characteristic_length(),
        volume / 5.0e-3,
        1e-13);
      // Pappus: a line sweeps 2 pi times the radius of its middle.
      EXPECT_RELATIVE(
        chamber.wall_area(),
        2.0 * pi * radius * 0.21 + pi * (radius + throat) *
          std::hypot(chamber.convergent_length(), radius - throat),
        1e-12);
      EXPECT_RELATIVE(
        chamber.cylinder_volume() + chamber.convergent_volume(),
        chamber.volume(),
        1e-15);
    }
  }
}

TEST(ThrustChamberGeometry, ContourJoinsFaceAndThroat)
{
  const ChamberGeometry<double> chamber {5.0e-3, 4.0, 30.0 * degree, 0.2};
  EXPECT_EQ(chamber.radius_at(0.0), chamber.chamber_radius());
  EXPECT_EQ(chamber.radius_at(0.2), chamber.chamber_radius());
  EXPECT_RELATIVE(
    chamber.radius_at(chamber.length()),
    chamber.throat_radius(),
    1e-14);
  EXPECT_RELATIVE(
    chamber.radius_at(0.2 + chamber.convergent_length() / 2.0),
    (chamber.chamber_radius() + chamber.throat_radius()) / 2.0,
    1e-14);
  EXPECT_RELATIVE(
    chamber.length(),
    0.2 + chamber.convergent_length(),
    1e-15);
}

TEST(ThrustChamberGeometry, NanIsNoPlaceInTheChamber)
{
  const ChamberGeometry<double> chamber {0.01, 3.0, 0.5, 0.2};
  EXPECT_TRUE(std::isnan(chamber.radius_at(nan_value)));
}

TEST(ThrustChamberGeometry, CharacteristicLengthSetsTheCylinder)
{
  const ChamberGeometry<double> chamber {
    ChamberGeometry<double>::from_characteristic_length(
      5.0e-3,
      4.0,
      30.0 * degree,
      1.1)};
  EXPECT_RELATIVE(chamber.characteristic_length(), 1.1, 1e-15);
  // The shortest chamber is the cone alone, and it is allowed.
  const ChamberGeometry<double> cone {5.0e-3, 4.0, 30.0 * degree, 0.0};
  const double shortest {cone.characteristic_length()};
  EXPECT_NEAR(
    ChamberGeometry<double>::from_characteristic_length(
      5.0e-3,
      4.0,
      30.0 * degree,
      shortest * (1.0 + 1e-15)).cylinder_length(),
    0.0,
    1e-15);
  EXPECT_THROW(
    ChamberGeometry<double>::from_characteristic_length(
      5.0e-3,
      4.0,
      30.0 * degree,
      shortest * (1.0 - 1e-9)),
    std::invalid_argument);
  // Without a contraction there is no cone and L* is the length.
  EXPECT_RELATIVE(
    ChamberGeometry<double>::from_characteristic_length(
      5.0e-3,
      1.0,
      30.0 * degree,
      0.7).length(),
    0.7,
    1e-15);
}

TEST(ThrustChamberGeometry, StayTimeIsGasOverFlow)
{
  // Sutton Eq. 8-10, with the density from the equation of state and the flow
  // from the choked throat.
  for (const double gamma : heat_capacity_ratios)
  {
    const CombustionProducts<double> gas {3500.0, 0.0225, gamma};
    const double pressure {1.7e7};
    const double throat {0.031};
    const double characteristic_length {0.95};
    EXPECT_RELATIVE(
      stay_time(characteristic_length, gas.characteristic_velocity(), gamma),
      gas.density_at(pressure) * characteristic_length * throat /
        forward_restriction_mass_flow(gas, throat, pressure, 3500.0, 0.0),
      1e-14);
  }
}

TEST(ThrustChamberGeometry, SuttonSampleDesign)
{
  // Sutton 9e, section 8.9: 50 kN, 4.826 MPa, C_F 1.90, L* 1.1 m and a chamber
  // twice as wide as the throat.
  const double throat {throat_area_for_thrust(50.0e3, 1.90, 4.826e6)};
  EXPECT_NEAR(throat, 54.53e-4, 0.005e-4);
  // The printed length of 29.9 cm needs the 1/3 that Eq. 8-8 leaves out: with
  // three times the cone volume the chamber would be shorter than the plain
  // cylinder of 27.5 cm, at any angle.
  const ChamberGeometry<double> chamber {
    ChamberGeometry<double>::from_characteristic_length(
      throat,
      4.0,
      35.88 * degree,
      1.1)};
  EXPECT_NEAR(chamber.length(), 0.299, 5e-5);
  EXPECT_NEAR(1.1 / 4.0, 0.275, 1e-15);
  EXPECT_GT(chamber.length(), 0.275);
}

TEST(ThrustChamberGeometry, RefusesWhatIsNoChamber)
{
  const auto make = [](
    const double area,
    const double ratio,
    const double angle,
    const double length)
  {
    return ChamberGeometry<double> {area, ratio, angle, length};
  };
  EXPECT_NO_THROW(make(1.0, 1.0, 0.5, 0.0));
  EXPECT_NO_THROW(make(1.0, 2.0, 89.0 * degree, 1.0));
  for (const double bad : {0.0, -1.0, nan_value, infinity})
  {
    EXPECT_THROW(make(bad, 2.0, 0.5, 1.0), std::invalid_argument);
    EXPECT_THROW(throat_area_for_thrust(bad, 1.9, 1e6), std::invalid_argument);
    EXPECT_THROW(throat_area_for_thrust(1e4, bad, 1e6), std::invalid_argument);
    EXPECT_THROW(throat_area_for_thrust(1e4, 1.9, bad), std::invalid_argument);
    EXPECT_THROW(
      ChamberGeometry<double>::from_characteristic_length(1.0, 2.0, 0.5, bad),
      std::invalid_argument);
  }
  for (const double bad : {0.999, -1.0, nan_value, infinity})
  {
    EXPECT_THROW(make(1.0, bad, 0.5, 1.0), std::invalid_argument);
  }
  for (const double bad : {0.0, pi / 2.0, 30.0, nan_value})
  {
    EXPECT_THROW(make(1.0, 2.0, bad, 1.0), std::invalid_argument);
  }
  for (const double bad : {-1e-9, nan_value, infinity})
  {
    EXPECT_THROW(make(1.0, 2.0, 0.5, bad), std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// Finite contraction
//------------------------------------------------------------------------------

TEST(ThrustChamberFiniteContraction, EntranceDrawsWhatTheThroatPasses)
{
  // The cylinder end is a restriction of area A_c whose back pressure is its
  // own static pressure. The flow through it must be that of the choked throat.
  for (const double gamma : heat_capacity_ratios)
  {
    const CombustionProducts<double> gas {3500.0, 0.0225, gamma};
    for (const double contraction : {1.02, 1.58, 2.5, 5.0, 12.0})
    {
      const NozzleEntranceState<double> entrance {nozzle_entrance_state(
        1.0e7,
        gas.characteristic_velocity(),
        gamma,
        contraction)};
      EXPECT_RELATIVE(
        forward_restriction_mass_flow(
          gas,
          contraction,
          1.0e7,
          3500.0,
          entrance.pressure),
        1.0e7 / gas.characteristic_velocity(),
        1e-11);
      // Energy: c_p T + v^2 / 2 = c_p T_c, with T from the entropy.
      const double temperature {3500.0 *
        std::pow(entrance.pressure / 1.0e7, (gamma - 1.0) / gamma)};
      EXPECT_RELATIVE(
        entrance.velocity * entrance.velocity / 2.0,
        gas.specific_heat_at_constant_pressure() * (3500.0 - temperature),
        1e-10);
      EXPECT_RELATIVE(
        entrance.impulse,
        entrance.pressure + entrance.pressure /
          (gas.specific_gas_constant() * temperature) *
          entrance.velocity * entrance.velocity,
        1e-11);
      EXPECT_LT(entrance.mach, 1.0);
    }
  }
}

TEST(ThrustChamberFiniteContraction, ConeTurnsTheImpulseIntoThatOfTheThroat)
{
  // Momentum of the cone: I A_c less the push of its wall is the impulse
  // p_t (1 + gamma) A_t of sonic flow. The pressure along the wall comes from
  // the area by the subsonic root at every station.
  for (const double gamma : {1.14, 1.4})
  {
    for (const double contraction : {1.5, 4.0})
    {
      const double velocity {1800.0};
      const auto impulse_at = [&](const double area)
      {
        return nozzle_entrance_state(1.0, velocity, gamma, area);
      };
      // Substituting area = 1 + (contraction - 1) s^2 takes the square root out
      // of the pressure near the throat.
      const double push {simpson(
        [&](const double s)
        {
          return impulse_at(1.0 + (contraction - 1.0) * s * s).pressure *
            2.0 * (contraction - 1.0) * s;
        },
        0.0,
        1.0,
        400)};
      EXPECT_RELATIVE(
        impulse_at(contraction).impulse * contraction - push,
        critical_pressure_ratio(gamma) * (1.0 + gamma),
        1e-8);
    }
  }
}

TEST(ThrustChamberFiniteContraction, LossIsTheEntropyOfHeatingMovingGas)
{
  // A frictionless heated duct is reversible: ds = dq / T with the static
  // temperature. With R ln p_0 = c_p ln T_0 - s this leaves
  // d ln p_0 = -(gamma M^2 / 2) d ln T_0, and along a constant impulse
  // T_0 ~ M^2 (1 + (gamma - 1) M^2 / 2) / (1 + gamma M^2)^2.
  for (const double gamma : heat_capacity_ratios)
  {
    for (const double mach : {0.05, 0.3, 0.6, 1.0})
    {
      const double loss {simpson(
        [&](const double m)
        {
          const double square {m * m};
          const double slope {2.0 + (gamma - 1.0) * square /
            (1.0 + (gamma - 1.0) / 2.0 * square) -
            4.0 * gamma * square / (1.0 + gamma * square)};
          return gamma / 2.0 * m * slope;
        },
        0.0,
        mach,
        2000)};
      EXPECT_NEAR(
        std::log(rayleigh_stagnation_pressure_ratio(mach, gamma)),
        -loss,
        1e-12);
    }
  }
}

TEST(ThrustChamberFiniteContraction, NasaFiniteAreaCombustor)
{
  // NASA TM-100785, Table III: O2/H2 in chemical equilibrium at a contraction
  // ratio of 1.58, gamma = 1.1449 at the end of the cylinder.
  const double mach {subsonic_mach_at_area_ratio(1.58, 1.1449)};
  EXPECT_NEAR(mach, 0.413, 5e-4);
  EXPECT_NEAR(
    1.0 / rayleigh_stagnation_pressure_ratio(mach, 1.1449),
    1.0848,
    1e-4);
}

TEST(ThrustChamberFiniteContraction, MachNumberIsTheSubsonicRoot)
{
  for (const double gamma : {1.02, 1.14, 1.4, 5.0 / 3.0})
  {
    for (const double ratio : {1.0 + 1e-6, 1.1, 3.0, 100.0, 1.0e6})
    {
      const double mach {subsonic_mach_at_area_ratio(ratio, gamma)};
      EXPECT_GT(mach, 0.0);
      EXPECT_LT(mach, 1.0);
      EXPECT_RELATIVE(area_ratio_at_mach(mach, gamma), ratio, 1e-14);
    }
    // Far upstream the gas is incompressible: M = (Gamma / sqrt gamma) / ratio.
    EXPECT_RELATIVE(
      subsonic_mach_at_area_ratio(1.0e6, gamma),
      flow_function(gamma) / std::sqrt(gamma) / 1.0e6,
      1e-11);
    EXPECT_EQ(subsonic_mach_at_area_ratio(1.0, gamma), 1.0);
    // Near the throat: ratio - 1 = 2 (1 - M)^2 / (gamma + 1).
    EXPECT_RELATIVE(
      1.0 - subsonic_mach_at_area_ratio(1.0 + 1e-8, gamma),
      std::sqrt((gamma + 1.0) / 2.0 * 1e-8),
      1e-3);
  }
}

TEST(ThrustChamberFiniteContraction, NanIsNoContraction)
{
  EXPECT_TRUE(std::isnan(subsonic_mach_at_area_ratio(nan_value, 1.2)));
  const NozzleEntranceState<double> state {
    nozzle_entrance_state(1.0e7, 1800.0, 1.2, nan_value)};
  EXPECT_TRUE(std::isnan(state.mach));
  EXPECT_TRUE(std::isnan(state.pressure));
  EXPECT_TRUE(std::isnan(state.velocity));
  EXPECT_TRUE(std::isnan(state.impulse));
}

TEST(ThrustChamberFiniteContraction, FacePressureBalancesTheJets)
{
  // The balance is the same in any unit of pressure.
  for (const double unit : {1.0, 1.0e-2, 1.0e-6})
  {
    const double impulse {1.0e7 * unit * unit};
    for (const double gas : {0.0, 0.04 * impulse, 0.9 * impulse})
    {
      for (const double liquid : {0.0, 35.0 * unit, 4000.0 * unit})
      {
        const double face {injector_face_pressure(impulse, gas, liquid)};
        EXPECT_GT(face, 0.0);
        EXPECT_RELATIVE(
          face + gas + liquid * std::sqrt(face),
          impulse,
          1e-15);
      }
    }
  }
  for (const double gas : {1.0e7, 2.0e7, nan_value})
  {
    EXPECT_THROW(
      injector_face_pressure(1.0e7, gas, 9.0),
      std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// Wall
//------------------------------------------------------------------------------

/// A copper-like metal in round numbers, not the data of an alloy.
WallMaterial<double> metal()
{
  return WallMaterial<double> {110.0e9, 17.0e-6, 0.33, 320.0};
}

TEST(ThrustChamberWall, HoopStressOfAThickCylinderFromDisplacements)
{
  // Second-order differences of u'' + u' / r - u / r^2 = 0 for the radial
  // displacement in plane strain, with the pressure inside and nothing outside.
  // The hoop stress at the bore must come out for any Poisson's ratio.
  const double inner {0.1};
  const double pressure {3.0e7};
  for (const double thickness : {0.005, 0.05, 0.2})
  {
    const auto bore_stress = [&](const int cells)
    {
      const double nu {0.29};
      const double c {1.0 / ((1.0 + nu) * (1.0 - 2.0 * nu))};
      const double h {thickness / cells};
      // u is a combination of two solutions grown from the bore: u = r exactly,
      // and one with u(r_i) = 1, u'(r_i) = 0 marched outward.
      // The first step from the equation: u'' = 1 / r^2, u''' = -3 / r^3.
      double previous {1.0};
      double current {1.0 + h * h / (2.0 * inner * inner) -
        h * h * h / (2.0 * inner * inner * inner)};
      for (int i {1}; i < cells; ++i)
      {
        const double r {inner + i * h};
        const double next {
          (current * (2.0 / (h * h) + 1.0 / (r * r)) -
            previous * (1.0 / (h * h) - 1.0 / (2.0 * h * r))) /
          (1.0 / (h * h) + 1.0 / (2.0 * h * r))};
        previous = current;
        current = next;
      }
      const double outer {inner + thickness};
      // One-sided slope at the outer surface, corrected by the equation:
      // u' = (u_n - u_{n-1}) / h + h u'' / 2, u'' = u / r^2 - u' / r.
      const double chord {(current - previous) / h};
      const double slope {(chord + h / 2.0 * current / (outer * outer)) /
        (1.0 + h / (2.0 * outer))};
      const auto radial = [&](const double du, const double u, const double r)
      {
        return c * ((1.0 - nu) * du + nu * u / r);
      };
      // sigma_r = -p inside and 0 outside for a r + b u.
      const double uniform {radial(1.0, 1.0, 1.0)};
      const double inside {radial(0.0, 1.0, inner)};
      const double outside {radial(slope, current, outer)};
      const double b {-pressure / (inside - outside)};
      const double a {-b * outside / uniform};
      return c * ((1.0 - nu) * (a * inner + b) / inner + nu * a);
    };
    const double coarse {bore_stress(2000)};
    const double fine {bore_stress(4000)};
    EXPECT_RELATIVE(
      inner_surface_hoop_stress(pressure, inner, thickness),
      (4.0 * fine - coarse) / 3.0,
      1e-6);
    // The mean carries half the bore pressure, whatever the distribution.
    EXPECT_RELATIVE(
      mean_hoop_stress(pressure, inner, thickness) * 2.0 * thickness,
      pressure * 2.0 * inner,
      1e-15);
  }
  EXPECT_RELATIVE(
    mean_hoop_stress(pressure, inner, shell_thickness(pressure, inner, 2.0e8)),
    2.0e8,
    1e-15);
}

TEST(ThrustChamberWall, SuttonReinforcingBand)
{
  // Sutton 9e, section 8.9: a band of 0.117 in^2 holds 3 in of a chamber
  // 6.87 in wide at 700 psi with 50 percent surge, factor 1.3, steel of
  // 120 000 psi.
  const double thickness {shell_thickness(
    700.0 * 1.5 * 1.3 * pound_per_square_inch,
    6.87 / 2.0 * inch,
    120000.0 * pound_per_square_inch)};
  EXPECT_NEAR(thickness / inch * 3.0, 0.117, 5e-4);
}

TEST(ThrustChamberWall, HeatedWallTakesTheStrainOfLeastEnergy)
{
  // The wall may expand as a whole. The expansion it takes minimizes the
  // elastic energy (E / (1 - nu)) (e - alpha T)^2 integrated through it.
  const WallMaterial<double> wall {metal()};
  const double thickness {0.7e-3};
  const double flux {8.0e7};
  const double drop {wall.temperature_drop(flux, thickness)};
  EXPECT_RELATIVE(drop, flux * thickness / 320.0, 1e-15);
  const auto temperature = [&](const double y)
  {
    return 500.0 + drop * y / thickness;
  };
  const auto stress = [&](const double strain, const double y)
  {
    return wall.elastic_modulus() / (1.0 - wall.poisson_ratio()) *
      (strain - wall.thermal_expansion_coefficient() * temperature(y));
  };
  // The energy is quadratic in the strain: three values give its minimum.
  const auto energy = [&](const double strain)
  {
    return simpson(
      [&](const double y)
      {
        return stress(strain, y) * stress(strain, y);
      },
      0.0,
      thickness,
      2);
  };
  const double step {1.0e-3};
  const double left {energy(0.0)};
  const double middle {energy(step)};
  const double right {energy(2.0 * step)};
  const double strain {step + step / 2.0 * (left - right) /
    (left - 2.0 * middle + right)};
  const double bending {wall.thermal_bending_stress(drop)};
  EXPECT_RELATIVE(stress(strain, thickness), -bending, 1e-10);
  EXPECT_RELATIVE(stress(strain, 0.0), bending, 1e-10);
  // Held at the cold length instead, the hot side sees twice as much, which is
  // still half of Sutton Eq. 8-12.
  const double cold {wall.thermal_expansion_coefficient() * temperature(0.0)};
  EXPECT_RELATIVE(stress(cold, thickness), -2.0 * bending, 1e-10);
  // A jacket at the temperature of the coolant side holds the mean expansion.
  EXPECT_RELATIVE(
    stress(cold, thickness / 2.0),
    wall.restrained_membrane_stress(drop / 2.0),
    1e-10);
}

TEST(ThrustChamberWall, ThermalStressIsTheMomentThatKeepsAPlateFlat)
{
  // Left alone, the plate would curve by alpha delta_T / t and be free of
  // stress. The moment D (1 + nu) alpha delta_T / t bends it back.
  const WallMaterial<double> wall {metal()};
  const double thickness {1.1e-3};
  const double drop {240.0};
  const double nu {wall.poisson_ratio()};
  const double stiffness {wall.elastic_modulus() * thickness * thickness *
    thickness / (12.0 * (1.0 - nu * nu))};
  const double moment {stiffness * (1.0 + nu) *
    wall.thermal_expansion_coefficient() * drop / thickness};
  EXPECT_RELATIVE(
    wall.thermal_bending_stress(drop),
    6.0 * moment / (thickness * thickness),
    1e-14);
}

TEST(ThrustChamberWall, StripTakesTheShapeOfLeastPotentialEnergy)
{
  // The deflection of a uniformly loaded strip on two supports with rotational
  // springs is a symmetric quartic, u = a s (1 - s) + b (s (1 - s))^2 with
  // s = x / w. Minimizing D int u''^2 / 2 + k u'(0)^2 - p int u over a and b is
  // then exact. Per unit length of channel, with w = 1 and p = 1:
  //   int u''^2 = 4 a^2 + 4 b^2 / 5,   (u'' = -2 a + b (2 - 12 s + 12 s^2))
  //   int u     = a / 6 + b / 30,   u'(0) = a.
  const double thickness {0.6e-3};
  const double width {1.0e-3};
  const double pressure {2.5e7};
  for (const double spring : {0.0, 0.3, 2.0, 25.0, 1.0e9})
  {
    // `spring` is k w / D. Setting the derivatives to zero with D = 1:
    const double a {(1.0 / 6.0) / (4.0 + 2.0 * spring)};
    const double b {(1.0 / 30.0) / (4.0 / 5.0)};
    const auto moment = [&](const double s)
    {
      // M = -u'', positive when the gas side, at larger u, is in tension.
      return 2.0 * a - b * (2.0 - 12.0 * s + 12.0 * s * s);
    };
    const ChannelWall<double> wall {
      width,
      thickness,
      spring / (spring + 2.0)};
    const double to_stress {
      6.0 * pressure * width * width / (thickness * thickness)};
    EXPECT_NEAR(
      wall.rib_root_bending_stress(pressure),
      -moment(0.0) * to_stress,
      1e-13 * to_stress);
    EXPECT_NEAR(
      wall.mid_channel_bending_stress(pressure),
      moment(0.5) * to_stress,
      1e-13 * to_stress);
  }
}

TEST(ThrustChamberWall, ShearCarriesHalfTheLoadToEachRib)
{
  const ChannelWall<double> wall {1.3e-3, 0.6e-3, 0.7};
  const double peak {wall.rib_root_shear_stress(4.0e7)};
  const double force {simpson(
    [&](const double y)
    {
      return peak * (1.0 - 4.0 * y * y / (0.6e-3 * 0.6e-3));
    },
    -0.3e-3,
    0.3e-3,
    2)};
  EXPECT_RELATIVE(force, 4.0e7 * 1.3e-3 / 2.0, 1e-14);
}

TEST(ThrustChamberWall, EffectiveStressDoesNotDependOnTheAxes)
{
  // sqrt(3 J_2) of the whole tensor, in axes turned at random.
  const WallStress<double> stress {130.0e6, -45.0e6, -28.0e6, 60.0e6};
  using Matrix = std::array<std::array<double, 3>, 3>;
  const Matrix tensor {{
    {stress.hoop, 0.0, stress.shear},
    {0.0, stress.axial, 0.0},
    {stress.shear, 0.0, stress.normal}}};
  const double u {0.31};
  const double v {1.27};
  const double w {-0.84};
  const Matrix turn {{
    {std::cos(u) * std::cos(v),
      std::cos(u) * std::sin(v) * std::sin(w) - std::sin(u) * std::cos(w),
      std::cos(u) * std::sin(v) * std::cos(w) + std::sin(u) * std::sin(w)},
    {std::sin(u) * std::cos(v),
      std::sin(u) * std::sin(v) * std::sin(w) + std::cos(u) * std::cos(w),
      std::sin(u) * std::sin(v) * std::cos(w) - std::cos(u) * std::sin(w)},
    {-std::sin(v), std::cos(v) * std::sin(w), std::cos(v) * std::cos(w)}}};
  Matrix turned {};
  for (std::size_t i {0}; i < 3; ++i)
  {
    for (std::size_t j {0}; j < 3; ++j)
    {
      for (std::size_t k {0}; k < 3; ++k)
      {
        for (std::size_t l {0}; l < 3; ++l)
        {
          turned[i][j] += turn[i][k] * tensor[k][l] * turn[j][l];
        }
      }
    }
  }
  const double mean {(turned[0][0] + turned[1][1] + turned[2][2]) / 3.0};
  double invariant {0.0};
  for (std::size_t i {0}; i < 3; ++i)
  {
    for (std::size_t j {0}; j < 3; ++j)
    {
      const double deviator {turned[i][j] - (i == j ? mean : 0.0)};
      invariant += deviator * deviator / 2.0;
    }
  }
  EXPECT_RELATIVE(stress.effective(), std::sqrt(3.0 * invariant), 1e-14);
}

TEST(ThrustChamberWall, SurfacesBalanceTheFluidsAndTheSectionCarriesNoForce)
{
  const WallMaterial<double> material {metal()};
  const ChannelWall<double> wall {1.0e-3, 0.7e-3, 0.72};
  const ChannelWallLoad<double> load {4.5e7, 2.0e7, 800.0, 600.0};
  EXPECT_RELATIVE(load.net_pressure(), 2.5e7, 1e-15);
  const ChannelWallStress<double> at {wall.stress(material, load)};
  // The fluid pushes on its surface, and there is no shear in a fluid at rest.
  for (const WallStress<double>& gas :
    {at.rib_root_gas_side, at.mid_channel_gas_side})
  {
    EXPECT_EQ(gas.normal, -2.0e7);
    EXPECT_EQ(gas.shear, 0.0);
  }
  for (const WallStress<double>& coolant :
    {at.rib_root_coolant_side, at.mid_channel_coolant_side})
  {
    EXPECT_EQ(coolant.normal, -4.5e7);
    EXPECT_EQ(coolant.shear, 0.0);
  }
  EXPECT_EQ(at.rib_root_gas_side.hoop, -at.rib_root_coolant_side.hoop);
  EXPECT_EQ(at.mid_channel_gas_side.axial, -at.mid_channel_coolant_side.axial);
  EXPECT_RELATIVE(at.rib_root_middle.normal, -3.25e7, 1e-15);
  // Heat stretches the coolant side. So does the pressure at the rib, while
  // midway between the ribs it stretches the gas side.
  const ChannelWallLoad<double> pressure_only {4.5e7, 2.0e7, 600.0, 600.0};
  const ChannelWallStress<double> cold {wall.stress(material, pressure_only)};
  EXPECT_GT(cold.rib_root_coolant_side.hoop, 0.0);
  EXPECT_GT(cold.mid_channel_gas_side.hoop, 0.0);
  EXPECT_GT(at.rib_root_coolant_side.hoop, cold.rib_root_coolant_side.hoop);
  EXPECT_LT(at.mid_channel_gas_side.hoop, cold.mid_channel_gas_side.hoop);
  // Statics: the moments at the rib and midway differ by p w^2 / 8, and moment
  // over stress is t^2 / 6.
  EXPECT_RELATIVE(
    (cold.mid_channel_gas_side.hoop + cold.rib_root_coolant_side.hoop) *
      0.7e-3 * 0.7e-3 / 6.0,
    2.5e7 * 1.0e-3 * 1.0e-3 / 8.0,
    1e-13);
  // Bending cannot contract the strip along the channel.
  EXPECT_RELATIVE(
    cold.rib_root_coolant_side.axial,
    0.33 * cold.rib_root_coolant_side.hoop,
    1e-15);
}

TEST(ThrustChamberWall, HotWallKeepsItsLengthAndCarriesNoForce)
{
  // Along the channel the wall stays straight, so its two sides are equally
  // long: (sigma_a - nu sigma_h) / E + alpha T is the same on both, at the rib
  // and midway. Around the chamber heat bends nothing, because the ribs hold
  // the wall flat: the moments still differ by p w^2 / 8.
  const WallMaterial<double> material {metal()};
  const double nu {material.poisson_ratio()};
  const double width {1.4e-3};
  const double thickness {0.6e-3};
  const double hot {840.0};
  const double cold {560.0};
  for (const double restraint : {0.0, 0.6, 1.0})
  {
    for (const double coolant_pressure : {5.0e7, 1.0e7})
    {
      const ChannelWallStress<double> at {
        ChannelWall<double> {width, thickness, restraint}.stress(
          material,
          ChannelWallLoad<double> {coolant_pressure, 2.2e7, hot, cold})};
      const double thermal {material.elastic_modulus() *
        material.thermal_expansion_coefficient() * (hot - cold)};
      for (const auto& [gas, coolant] : {
        std::pair {at.rib_root_gas_side, at.rib_root_coolant_side},
        std::pair {at.mid_channel_gas_side, at.mid_channel_coolant_side}})
      {
        EXPECT_NEAR(gas.hoop + coolant.hoop, 0.0, 1e-14 * thermal);
        EXPECT_NEAR(gas.axial + coolant.axial, 0.0, 1e-14 * thermal);
        EXPECT_NEAR(
          gas.axial - nu * gas.hoop + thermal,
          coolant.axial - nu * coolant.hoop,
          1e-14 * thermal);
      }
      EXPECT_RELATIVE(
        (at.mid_channel_gas_side.hoop - at.rib_root_gas_side.hoop) *
          thickness * thickness / 6.0,
        (coolant_pressure - 2.2e7) * width * width / 8.0,
        1e-12);
      // Without the pressure, heat alone remains on both.
      EXPECT_RELATIVE(
        at.rib_root_coolant_side.hoop +
          4.0 * restraint / (6.0 - 4.0 * restraint) *
            at.mid_channel_coolant_side.hoop,
        thermal / (2.0 * (1.0 - nu)) *
          (1.0 + 4.0 * restraint / (6.0 - 4.0 * restraint)),
        1e-12);
    }
  }
}

TEST(ThrustChamberWall, EveryPointCanGovern)
{
  // The strength falls steeply, so that a wrong temperature shows.
  const TemperatureDependentStrength<double> strength {
    {{300.0, 3.0e8}, {1000.0, 0.2e8}}};
  // Hardly expands, so that the pressure decides. Not the data of an alloy.
  const WallMaterial<double> stiff {110.0e9, 1.0e-8, 0.33, 320.0};
  struct Case
  {
    WallMaterial<double> material;
    double width_over_thickness;
    double restraint;
    double coolant_pressure;
    double gas_pressure;
    double hot;
    std::size_t governing;
  };
  for (const Case& c : {
    Case {metal(), 1.0, 1.0, 4.0e7, 1.0e7, 900.0, 0},
    Case {stiff, 3.0, 1.0, 4.0e7, 0.4e7, 601.0, 1},
    Case {stiff, 1.5, 1.0, 4.0e7, 0.2e7, 610.0, 2},
    Case {stiff, 4.0, 0.2, 4.0e7, 1.0e7, 700.0, 3},
    Case {stiff, 3.0, 0.3, 0.4e7, 4.0e7, 601.0, 4}})
  {
    const ChannelWall<double> wall {
      c.width_over_thickness * 0.8e-3,
      0.8e-3,
      c.restraint};
    const ChannelWallLoad<double> load {
      c.coolant_pressure,
      c.gas_pressure,
      c.hot,
      600.0};
    const ChannelWallStress<double> at {wall.stress(c.material, load)};
    const double middle {(c.hot + 600.0) / 2.0};
    const std::array<double, 5> margins {
      strength.margin(c.hot, at.rib_root_gas_side.effective()),
      strength.margin(600.0, at.rib_root_coolant_side.effective()),
      strength.margin(middle, at.rib_root_middle.effective()),
      strength.margin(c.hot, at.mid_channel_gas_side.effective()),
      strength.margin(600.0, at.mid_channel_coolant_side.effective())};
    const auto least = std::min_element(margins.begin(), margins.end());
    EXPECT_EQ(
      static_cast<std::size_t>(least - margins.begin()),
      c.governing);
    EXPECT_EQ(wall.minimum_margin(c.material, load, strength), *least);
  }
}

TEST(ThrustChamberWall, MarginIsTheLeastAndDependsOnRatiosOnly)
{
  const ChannelWall<double> wall {1.0e-3, 0.7e-3, 0.72};
  const TemperatureDependentStrength<double> strength {
    {{300.0, 3.0e8}, {600.0, 2.4e8}, {900.0, 1.0e8}}};
  const ChannelWallLoad<double> load {4.5e7, 2.0e7, 800.0, 600.0};
  const double margin {wall.minimum_margin(metal(), load, strength)};
  const ChannelWallStress<double> at {wall.stress(metal(), load)};
  const std::array<double, 5> margins {
    strength.margin(800.0, at.rib_root_gas_side.effective()),
    strength.margin(600.0, at.rib_root_coolant_side.effective()),
    strength.margin(700.0, at.rib_root_middle.effective()),
    strength.margin(800.0, at.mid_channel_gas_side.effective()),
    strength.margin(600.0, at.mid_channel_coolant_side.effective())};
  EXPECT_EQ(margin, *std::min_element(margins.begin(), margins.end()));
  // Moduli, pressures and strengths three times as large: the same strains and
  // the same margin.
  const TemperatureDependentStrength<double> stronger {
    {{300.0, 9.0e8}, {600.0, 7.2e8}, {900.0, 3.0e8}}};
  EXPECT_RELATIVE(
    wall.minimum_margin(
      WallMaterial<double> {330.0e9, 17.0e-6, 0.33, 320.0},
      ChannelWallLoad<double> {1.35e8, 6.0e7, 800.0, 600.0},
      stronger),
    margin,
    1e-13);
  EXPECT_THROW(
    wall.minimum_margin(
      metal(),
      ChannelWallLoad<double> {4.5e7, 2.0e7, 901.0, 600.0},
      strength),
    std::invalid_argument);
}

TEST(ThrustChamberWall, NasaLigamentExample)
{
  // NASA CR-165585, Appendix A: 547 psi on 0.0664 in, 0.035 in thick, yield at
  // 9000 psi. Root moment over yield moment S t^2 / 4 is 0.0729.
  const ChannelWall<double> ligament {0.0664 * inch, 0.035 * inch, 1.0};
  const double stress {ligament.rib_root_bending_stress(
    547.0 * pound_per_square_inch) / pound_per_square_inch};
  EXPECT_NEAR(stress / 6.0 / (9000.0 / 4.0), 0.0729, 5e-5);
  // 200 F across copper at 17e6 psi and 9.5e-6 / F gives the plastic strain
  // sigma^2 / (3 E S) = 0.00116.
  const WallMaterial<double> copper {
    17.0e6 * pound_per_square_inch,
    9.5e-6 * 1.8,
    0.3,
    391.0};
  const double thermal {
    copper.thermal_bending_stress(200.0 / 1.8) / pound_per_square_inch};
  EXPECT_NEAR(thermal * thermal / (3.0 * 17.0e6 * 9000.0), 0.00116, 5e-6);
}

TEST(ThrustChamberWall, RefusesWhatIsNoWall)
{
  for (const double bad : {0.0, -1.0, nan_value, infinity})
  {
    EXPECT_THROW(
      (WallMaterial<double> {bad, 1e-5, 0.3, 300.0}),
      std::invalid_argument);
    EXPECT_THROW(
      (WallMaterial<double> {1e11, 1e-5, 0.3, bad}),
      std::invalid_argument);
    EXPECT_THROW(
      (ChannelWallLoad<double> {bad, 1e6, 700.0, 500.0}),
      std::invalid_argument);
    EXPECT_THROW(
      (ChannelWallLoad<double> {2e6, bad, 700.0, 500.0}),
      std::invalid_argument);
    EXPECT_THROW(
      (ChannelWallLoad<double> {2e6, 1e6, bad, 500.0}),
      std::invalid_argument);
    EXPECT_THROW(
      (ChannelWallLoad<double> {2e6, 1e6, 700.0, bad}),
      std::invalid_argument);
    EXPECT_THROW((ChannelWall<double> {bad, 1e-3, 1.0}), std::invalid_argument);
    EXPECT_THROW((ChannelWall<double> {1e-3, bad, 1.0}), std::invalid_argument);
  }
  for (const double bad : {-1e-6, nan_value, infinity})
  {
    EXPECT_THROW(
      (WallMaterial<double> {1e11, bad, 0.3, 300.0}),
      std::invalid_argument);
  }
  for (const double bad : {-1.0, 0.5, 33.0, nan_value})
  {
    EXPECT_THROW(
      (WallMaterial<double> {1e11, 1e-5, bad, 300.0}),
      std::invalid_argument);
  }
  // No expansion, and a material that is almost incompressible.
  EXPECT_NO_THROW((WallMaterial<double> {1e11, 0.0, 0.49, 300.0}));
  for (const double bad : {-0.01, 1.01, nan_value})
  {
    EXPECT_THROW(
      (ChannelWall<double> {1e-3, 1e-3, bad}),
      std::invalid_argument);
  }
}

TEST(ThrustChamberStrength, IsDataAndNothingElse)
{
  // Yield strength of HIPed and brazed GRCop-84, NASA/TM-2012-217108, Eq. 6b:
  // 148.7 + 0.077 T - 1.74e-4 T^2 MPa at the test temperatures.
  const auto regression = [](const double t)
  {
    return (148.7 + 0.077 * t - 1.74e-4 * t * t) * 1.0e6;
  };
  std::vector<StrengthPoint<double>> points;
  for (const double t : {298.0, 473.0, 673.0, 873.0, 1073.0})
  {
    points.push_back({t, regression(t)});
  }
  const TemperatureDependentStrength<double> strength {points};
  for (const StrengthPoint<double>& point : strength.points())
  {
    EXPECT_EQ(strength.at(point.temperature), point.strength);
  }
  // A chord lies below a concave curve by at most c h^2 / 4, c the coefficient
  // of the square.
  for (double t {298.0}; t < 1073.0; t += 7.0)
  {
    const double below {regression(t) - strength.at(t)};
    EXPECT_GE(below, -1.0);
    EXPECT_LE(below, 1.74e2 * 200.0 * 200.0 / 4.0 + 1.0);
  }
  EXPECT_EQ(strength.margin(873.0, regression(873.0)), 0.0);
  EXPECT_RELATIVE(margin_of_safety(3.0, 2.0), 0.5, 1e-15);
  for (const double outside : {297.9, 1073.1, nan_value})
  {
    EXPECT_THROW(strength.at(outside), std::invalid_argument);
    EXPECT_THROW(strength.margin(outside, 1.0e6), std::invalid_argument);
  }
  // Two points are enough for a straight line.
  const TemperatureDependentStrength<double> line {
    {{300.0, 2.0e8}, {500.0, 1.0e8}}};
  EXPECT_RELATIVE(line.at(450.0), 1.25e8, 1e-15);
  using Points = std::vector<StrengthPoint<double>>;
  for (const Points& bad : {
    Points {},
    Points {{300.0, 1.0e8}},
    Points {{300.0, 1.0e8}, {300.0, 0.9e8}},
    Points {{300.0, 1.0e8}, {200.0, 0.9e8}},
    Points {{0.0, 1.0e8}, {200.0, 0.9e8}},
    Points {{300.0, 1.0e8}, {400.0, 0.0}},
    Points {{300.0, nan_value}, {400.0, 1.0e8}},
    Points {{300.0, 1.0e8}, {nan_value, 0.9e8}},
    Points {{300.0, 1.0e8}, {infinity, 0.9e8}}})
  {
    EXPECT_THROW(
      TemperatureDependentStrength<double> {bad},
      std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// The design
//------------------------------------------------------------------------------

/// Case A of the note: Sutton's sample engine with all flow through the face.
ThrustChamberRequirements<double> liquid_requirements()
{
  return ThrustChamberRequirements<double> {
    50.0e3,
    4.826e6,
    1.90,
    50.0e3 / (1.90 * 15.446),
    1.24,
    2.30,
    1.1,
    4.0,
    35.88 * degree,
    200.0e6,
    {IncompressibleLiquid<double> {1140.0},
      0.2,
      OrificePattern<double> {0.8, 2.0e-3, 2},
      25.0 * degree},
    {IncompressibleLiquid<double> {810.0},
      0.2,
      OrificePattern<double> {0.8, 1.5e-3, 2},
      25.0 * degree}};
}

/// Case B of the note: round numbers of the size of a full-flow engine.
ThrustChamberRequirements<double> gas_requirements()
{
  return ThrustChamberRequirements<double> {
    2.0e6,
    30.0e6,
    1.85,
    1800.0,
    1.14,
    2.0,
    1.0,
    2.5,
    30.0 * degree,
    400.0e6,
    {CombustionProducts<double> {750.0, 0.032, 1.33},
      0.15,
      OrificePattern<double> {0.85, 8.0e-3, 1},
      0.0},
    {CombustionProducts<double> {850.0, 0.018, 1.20},
      0.20,
      OrificePattern<double> {0.85, 8.0e-3, 1},
      0.0}};
}

/// Liquid oxygen with a gaseous fuel, the usual coaxial injector.
ThrustChamberRequirements<double> mixed_requirements()
{
  ThrustChamberRequirements<double> requirements {gas_requirements()};
  requirements.chamber_pressure = 1.0e7;
  requirements.mixture_ratio = 5.5;
  requirements.oxidizer = {
    IncompressibleLiquid<double> {1130.0},
    0.25,
    OrificePattern<double> {0.7, 4.0e-3, 1},
    0.1};
  return requirements;
}

/// An engine that knows its hardware, its propellants and its manifold
/// pressures and has to find out by itself at what pressure it runs.
struct RunningEngine
{
  const ThrustChamberRequirements<double>& propellants;
  const ThrustChamberDesign<double>& hardware;

  double jet_flow(
    const InjectorRequirement<double>& side,
    const InjectorSide<double>& built,
    const double face) const
  {
    return built.orifices.mass_flow(side.fluid, built.manifold_pressure, face);
  }

  double jet_momentum(
    const InjectorRequirement<double>& side,
    const InjectorSide<double>& built,
    const double face) const
  {
    return jet_flow(side, built, face) * std::cos(side.jet_inclination) *
      side.fluid.jet_velocity(
        built.orifices.discharge_coefficient(),
        built.manifold_pressure,
        face);
  }

  double injected(const double face) const
  {
    return jet_flow(propellants.oxidizer, hardware.oxidizer, face) +
      jet_flow(propellants.fuel, hardware.fuel, face);
  }

  /// The stagnation pressure at the nozzle for a face pressure, from the
  /// momentum balance with the jets as they are at that face pressure.
  double nozzle_pressure(const double face) const
  {
    const double area {hardware.geometry.chamber_area()};
    const double impulse {face +
      (jet_momentum(propellants.oxidizer, hardware.oxidizer, face) +
        jet_momentum(propellants.fuel, hardware.fuel, face)) / area};
    const double mach {subsonic_mach_at_area_ratio(
      hardware.geometry.contraction_ratio(),
      propellants.heat_capacity_ratio)};
    return impulse * rayleigh_stagnation_pressure_ratio(
      mach,
      propellants.heat_capacity_ratio);
  }

  /// The face pressure at which the throat passes what the holes inject.
  double running_face_pressure() const
  {
    const double lowest {0.75 * std::max(
      hardware.oxidizer.manifold_pressure,
      hardware.fuel.manifold_pressure)};
    const double highest {std::min(
      hardware.oxidizer.manifold_pressure,
      hardware.fuel.manifold_pressure)};
    return root_between(
      [&](const double face)
      {
        return injected(face) - nozzle_pressure(face) *
          hardware.geometry.throat_area() / propellants.characteristic_velocity;
      },
      lowest,
      highest * (1.0 - 1e-12));
  }
};

TEST(ThrustChamberDesign, FinishedHardwareRunsAtTheDesignPoint)
{
  for (const ThrustChamberRequirements<double>& requirements :
    {liquid_requirements(), gas_requirements(), mixed_requirements()})
  {
    const ThrustChamberDesign<double> design {
      design_thrust_chamber(requirements)};
    const RunningEngine engine {requirements, design};
    const double face {engine.running_face_pressure()};
    EXPECT_RELATIVE(face, design.injector_face_pressure, 1e-12);
    const double pressure {engine.nozzle_pressure(face)};
    EXPECT_RELATIVE(pressure, requirements.chamber_pressure, 1e-12);
    EXPECT_RELATIVE(
      requirements.thrust_coefficient * pressure *
        design.geometry.throat_area(),
      requirements.thrust,
      1e-12);
    EXPECT_RELATIVE(
      engine.jet_flow(requirements.oxidizer, design.oxidizer, face) /
        engine.jet_flow(requirements.fuel, design.fuel, face),
      requirements.mixture_ratio,
      1e-11);
    EXPECT_RELATIVE(engine.injected(face), design.mass_flow, 1e-11);
    // The required numbers come back out of the hardware.
    for (const auto& [side, wanted] : {
      std::pair {&design.oxidizer, &requirements.oxidizer},
      std::pair {&design.fuel, &requirements.fuel}})
    {
      EXPECT_RELATIVE(
        stiffness_ratio(side->pressure_drop, design.injector_face_pressure),
        wanted->stiffness_ratio,
        1e-14);
      EXPECT_RELATIVE(
        side->manifold_pressure - side->pressure_drop,
        design.injector_face_pressure,
        1e-14);
      EXPECT_EQ(
        side->orifices.count() % wanted->pattern.orifices_per_element(),
        0u);
    }
    EXPECT_RELATIVE(
      design.geometry.characteristic_length(),
      requirements.characteristic_length,
      1e-14);
    EXPECT_RELATIVE(
      design.geometry.chamber_area(),
      requirements.contraction_ratio * design.geometry.throat_area(),
      1e-15);
    EXPECT_RELATIVE(
      mean_hoop_stress(
        design.nozzle_entrance.impulse,
        design.geometry.chamber_radius(),
        design.shell_thickness),
      requirements.allowable_hoop_stress,
      1e-14);
    EXPECT_GE(design.nozzle_entrance.impulse, design.injector_face_pressure);
  }
}

TEST(ThrustChamberDesign, WorkedCasesOfTheNote)
{
  // References: the balance laws solved with mpmath 1.3.0 at 40 digits by root
  // finding, without a closed form of the note; inputs as in cases A and B.
  const ThrustChamberDesign<double> a {
    design_thrust_chamber(liquid_requirements())};
  EXPECT_RELATIVE(a.injector_face_pressure, 4868875.726829124, 1e-14);
  EXPECT_RELATIVE(a.nozzle_entrance.impulse, 4891295.985464357, 1e-14);
  EXPECT_RELATIVE(a.nozzle_entrance.mach, 0.14916257543003, 1e-13);
  EXPECT_RELATIVE(a.geometry.cylinder_length(), 0.24140230716996, 1e-13);
  EXPECT_RELATIVE(a.geometry.wall_area(), 0.15429535217891, 1e-13);
  EXPECT_RELATIVE(a.stay_time, 0.0014994736511232, 1e-13);
  EXPECT_RELATIVE(a.oxidizer.jet_velocity, 33.066018307721, 1e-13);
  EXPECT_RELATIVE(a.fuel.orifices.total_area(), 1.4730763384969e-4, 1e-13);
  EXPECT_EQ(a.oxidizer.orifices.count(), 90u);
  EXPECT_EQ(a.fuel.orifices.count(), 84u);
  // The gas constant of the library has ten digits, that of the reference
  // fifteen. They differ by 2e-11.
  const ThrustChamberDesign<double> b {
    design_thrust_chamber(gas_requirements())};
  EXPECT_RELATIVE(b.injector_face_pressure, 29389847.84932271, 1e-11);
  EXPECT_RELATIVE(b.nozzle_entrance.impulse, 30987225.47420058, 1e-14);
  EXPECT_RELATIVE(b.oxidizer.jet_velocity, 198.50594659605, 3e-11);
  EXPECT_RELATIVE(b.fuel.jet_velocity, 321.80803800294, 3e-11);
  EXPECT_RELATIVE(b.oxidizer.orifices.total_area(), 1.3038731971105e-2, 3e-11);
  EXPECT_RELATIVE(b.fuel.orifices.diameter(), 7.9927608065035e-3, 3e-11);
  EXPECT_EQ(b.oxidizer.orifices.count(), 259u);
  EXPECT_EQ(b.fuel.orifices.count(), 162u);
  // Gas jets carry so much momentum that the face sees less than p_c.
  EXPECT_LT(b.injector_face_pressure, 30.0e6);
  EXPECT_GT(a.injector_face_pressure, 4.826e6);
}

TEST(ThrustChamberDesign, SimilarEnginesHaveTheSameShape)
{
  // Pressures, thrust, densities and allowable stress all times lambda leave
  // every length and every speed as they were.
  const ThrustChamberRequirements<double> requirements {mixed_requirements()};
  const ThrustChamberDesign<double> design {
    design_thrust_chamber(requirements)};
  const double lambda {3.0};
  ThrustChamberRequirements<double> dense {requirements};
  dense.thrust *= lambda;
  dense.chamber_pressure *= lambda;
  dense.allowable_hoop_stress *= lambda;
  dense.oxidizer.fluid = IncompressibleLiquid<double> {lambda * 1130.0};
  const ThrustChamberDesign<double> similar {design_thrust_chamber(dense)};
  EXPECT_RELATIVE(
    similar.injector_face_pressure,
    lambda * design.injector_face_pressure,
    1e-14);
  EXPECT_RELATIVE(similar.mass_flow, lambda * design.mass_flow, 1e-14);
  EXPECT_RELATIVE(
    similar.geometry.wall_area(),
    design.geometry.wall_area(),
    1e-14);
  EXPECT_RELATIVE(similar.shell_thickness, design.shell_thickness, 1e-14);
  EXPECT_RELATIVE(similar.stay_time, design.stay_time, 1e-14);
  for (const auto& [scaled, original] : {
    std::pair {&similar.oxidizer, &design.oxidizer},
    std::pair {&similar.fuel, &design.fuel}})
  {
    EXPECT_RELATIVE(scaled->jet_velocity, original->jet_velocity, 1e-13);
    EXPECT_EQ(scaled->orifices.count(), original->orifices.count());
    EXPECT_RELATIVE(
      scaled->orifices.diameter(),
      original->orifices.diameter(),
      1e-13);
  }
}

TEST(ThrustChamberDesign, SinglePrecisionFindsTheSameEngine)
{
  const ThrustChamberRequirements<float> requirements {
    50.0e3f,
    4.826e6f,
    1.90f,
    1703.74f,
    1.24f,
    2.30f,
    1.1f,
    4.0f,
    0.6262f,
    200.0e6f,
    {IncompressibleLiquid<float> {1140.0f},
      0.2f,
      OrificePattern<float> {0.8f, 2.0e-3f, 2},
      0.43633f},
    {IncompressibleLiquid<float> {810.0f},
      0.2f,
      OrificePattern<float> {0.8f, 1.5e-3f, 2},
      0.43633f}};
  const ThrustChamberDesign<float> design {
    design_thrust_chamber(requirements)};
  EXPECT_RELATIVE(design.injector_face_pressure, 4868875.7f, 1e-4f);
  EXPECT_RELATIVE(design.nozzle_entrance.mach, 0.1491626f, 1e-4f);
  EXPECT_EQ(design.oxidizer.orifices.count(), 90u);
}

TEST(ThrustChamberDesign, RefusesImpossibleRequirements)
{
  using Requirements = ThrustChamberRequirements<double>;
  const auto refused = [](const auto& change)
  {
    Requirements requirements {gas_requirements()};
    change(requirements);
    EXPECT_THROW(design_thrust_chamber(requirements), std::invalid_argument);
  };
  EXPECT_NO_THROW(design_thrust_chamber(gas_requirements()));
  for (double Requirements::* const field : {
    &Requirements::thrust,
    &Requirements::chamber_pressure,
    &Requirements::thrust_coefficient,
    &Requirements::characteristic_velocity,
    &Requirements::heat_capacity_ratio,
    &Requirements::mixture_ratio,
    &Requirements::characteristic_length,
    &Requirements::contraction_ratio,
    &Requirements::convergent_half_angle,
    &Requirements::allowable_hoop_stress})
  {
    for (const double bad : {0.0, -1.0, nan_value, infinity})
    {
      refused([&](Requirements& r) { r.*field = bad; });
    }
  }
  for (InjectorRequirement<double> Requirements::* const side :
    {&Requirements::oxidizer, &Requirements::fuel})
  {
    for (const double bad : {0.0, -0.2, nan_value, infinity})
    {
      refused([&](Requirements& r) { (r.*side).stiffness_ratio = bad; });
    }
    for (const double bad : {-0.1, 90.0 * degree, 25.0, nan_value})
    {
      refused([&](Requirements& r) { (r.*side).jet_inclination = bad; });
    }
    // Stiff enough to choke a gas.
    refused([&](Requirements& r) { (r.*side).stiffness_ratio = 0.9; });
  }
  // Wrong units: degrees, MPa, mm.
  refused([](Requirements& r) { r.convergent_half_angle = 30.0; });
  refused([](Requirements& r) { r.chamber_pressure = 30.0; });
  refused([](Requirements& r) { r.heat_capacity_ratio = 1.0; });
  // A chamber too short for its own cone.
  refused([](Requirements& r) { r.characteristic_length = 0.1; });
}

TEST(ThrustChamberDesign, HolesOfBothPropellantsShareTheFace)
{
  // Softer injectors need more holes. Each propellant alone would fit; what
  // counts is the sum.
  const auto with_stiffness = [](const double oxidizer, const double fuel)
  {
    ThrustChamberRequirements<double> requirements {gas_requirements()};
    requirements.oxidizer.stiffness_ratio = oxidizer;
    requirements.fuel.stiffness_ratio = fuel;
    return requirements;
  };
  const ThrustChamberDesign<double> full {
    design_thrust_chamber(with_stiffness(0.0155, 0.008))};
  const double face {full.geometry.chamber_area()};
  const double oxidizer_share {full.oxidizer.orifices.total_area() / face};
  const double fuel_share {full.fuel.orifices.total_area() / face};
  EXPECT_GT(oxidizer_share, 0.4);
  EXPECT_GT(fuel_share, 0.4);
  EXPECT_LT(oxidizer_share + fuel_share, 1.0);
  // The area goes with the root of the pressure drop, so 1.6 times less of it
  // is 1.26 times the area: 0.55 each, and 1.1 together.
  EXPECT_THROW(
    design_thrust_chamber(with_stiffness(0.0155 / 1.6, 0.008 / 1.6)),
    std::invalid_argument);
  EXPECT_LT(1.27 * std::max(oxidizer_share, fuel_share), 1.0);
  // One propellant may take more than half, if the other leaves it the room.
  for (const auto& [oxidizer, fuel] : {
    std::pair {0.0155 / 1.8, 0.008 * 3.0},
    std::pair {0.0155 * 3.0, 0.008 / 1.8}})
  {
    const ThrustChamberDesign<double> uneven {
      design_thrust_chamber(with_stiffness(oxidizer, fuel))};
    EXPECT_GT(
      std::max(
        uneven.oxidizer.orifices.total_area(),
        uneven.fuel.orifices.total_area()),
      0.5 * face);
  }
}

} // namespace LiquidRocketEngineThrustChamber
} // namespace GoogleUnitTests
