//------------------------------------------------------------------------------
/// \file Propellants_tests.cpp
/// \brief The propellants against physics that their equations do not contain.
///
/// Derivation: documents/derivations/CryogenicPropellantProperties.md; an
/// equation number or section in parentheses is one of that note. The Rust twin
/// is tested with the derivatives of its potential, with the published check
/// values and with CoolProp. The questions here are others: what the energy
/// levels of the molecules give for the ideal gas, what densities alone say
/// about enthalpy and entropy, whether a cycle through the two phases does the
/// work of Carnot, how a gas of hard, attracting spheres conducts momentum.
//------------------------------------------------------------------------------
#include "Propulsion/LiquidRocketEngine/Propellants/Process.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Propellant.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Substances.h"

#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

using namespace Propulsion::LiquidRocketEngine::Propellants;

namespace GoogleUnitTests
{
namespace LiquidRocketEnginePropellants
{

using Error = PropellantError<double>;

static_assert(Propellant<ReferenceFluid<double>, double>);
static_assert(Propellant<CubicFluid<float>, float>);
static_assert(Propellant<CompressedLiquid<double>, double>);

constexpr double atmosphere {101325.0};
constexpr double nan_value {std::numeric_limits<double>::quiet_NaN()};
constexpr double infinity {std::numeric_limits<double>::infinity()};

#define EXPECT_RELATIVE(computed, expected, tolerance) \
  EXPECT_NEAR(computed, expected, (tolerance) * std::abs(expected))

/// Calls a function with every fluid that has a vapor.
template <typename Function>
void for_each_fluid(const Function& function)
{
  {
    SCOPED_TRACE("oxygen");
    function(oxygen());
  }
  {
    SCOPED_TRACE("methane");
    function(methane());
  }
  {
    SCOPED_TRACE("parahydrogen");
    function(parahydrogen());
  }
  {
    SCOPED_TRACE("cubic oxygen");
    function(cubic_oxygen());
  }
  {
    SCOPED_TRACE("cubic methane");
    function(cubic_methane());
  }
  {
    SCOPED_TRACE("cubic parahydrogen");
    function(cubic_parahydrogen());
  }
}

/// Simpson's rule on an even number of intervals.
template <typename Function>
double integral(
  const Function& function,
  const double from,
  const double to,
  const int intervals)
{
  const double step {(to - from) / intervals};
  double sum {function(from) + function(to)};
  for (int i {1}; i < intervals; ++i)
  {
    sum += (i % 2 == 0 ? 2.0 : 4.0) * function(from + i * step);
  }
  return sum * step / 3.0;
}

//------------------------------------------------------------------------------
// The ideal gas from the energy levels of the molecule
//------------------------------------------------------------------------------

/// h c / k in K cm.
constexpr double second_radiation_constant {1.438776877};

/// ln q of the rotation and the vibration, apart from constants, and its first
/// two derivatives by ln T. Enthalpy, entropy and heat capacity at constant
/// pressure over R follow with the translation: with L = ln q,
///   h/(R T) = 5/2 + L',  s/R = 5/2 ln T - ln p + L + L',
///   c_p/R = 5/2 + L' + L''.
struct PartitionFunction
{
  double logarithm;
  double first;
  double second;
};

/// Levels of energy k theta with their weights.
PartitionFunction from_levels(
  const std::vector<std::pair<double, double>>& weight_and_theta,
  const double temperature)
{
  double sum {0.0};
  double mean {0.0};
  double square {0.0};
  for (const auto& [weight, theta] : weight_and_theta)
  {
    const double x {theta / temperature};
    const double population {weight * std::exp(-x)};
    sum += population;
    mean += population * x;
    square += population * x * x;
  }
  mean /= sum;
  square /= sum;
  return {std::log(sum), mean, square - mean * mean - mean};
}

PartitionFunction harmonic_oscillator(
  const double wave_number,
  const double temperature)
{
  const double x {second_radiation_constant * wave_number / temperature};
  const double occupation {1.0 / std::expm1(x)};
  return {
    -std::log1p(-std::exp(-x)),
    x * occupation,
    x * x * occupation * (1.0 + occupation) - x * occupation};
}

PartitionFunction operator+(
  const PartitionFunction& a,
  const PartitionFunction& b)
{
  return {
    a.logarithm + b.logarithm,
    a.first + b.first,
    a.second + b.second};
}

/// Rotation far above its quanta: q proportional to T^(degrees / 2).
PartitionFunction classical_rotation(
  const double degrees,
  const double temperature)
{
  return {0.5 * degrees * std::log(temperature), 0.5 * degrees, 0.0};
}

/// NIST Chemistry WebBook, SRD 69, accessed 2026-12-25: selected fundamental
/// frequencies of methane in 1/cm (webbook.nist.gov/cgi/cbook.cgi?ID=C74828).
PartitionFunction methane_molecule(const double temperature)
{
  PartitionFunction sum {classical_rotation(3.0, temperature)};
  for (const auto& [wave_number, degeneracy] :
    std::vector<std::pair<double, int>> {
      {2917.0, 1}, {1534.0, 2}, {3019.0, 3}, {1306.0, 3}})
  {
    for (int i {0}; i < degeneracy; ++i)
    {
      sum = sum + harmonic_oscillator(wave_number, temperature);
    }
  }
  return sum;
}

/// The same source, ID=C7782447: omega_e - 2 omega_e x_e, and the first excited
/// electronic state, with degeneracy 2 over the 3 of the ground state.
PartitionFunction oxygen_molecule(const double temperature)
{
  return classical_rotation(2.0, temperature) +
    harmonic_oscillator(1580.193 - 2.0 * 11.981, temperature) +
    from_levels(
      {{3.0, 0.0}, {2.0, second_radiation_constant * 7918.1}},
      temperature);
}

/// The same source, ID=C1333740: only even rotational levels J exist, each
/// 2 J + 1 times, at J (J + 1) times B_0 = B_e - alpha_e / 2.
PartitionFunction parahydrogen_molecule(const double temperature)
{
  const double theta {second_radiation_constant * (60.8530 - 0.5 * 3.0622)};
  std::vector<std::pair<double, double>> levels {};
  for (int j {0}; j <= 20; j += 2)
  {
    levels.emplace_back(2.0 * j + 1.0, theta * j * (j + 1));
  }
  return from_levels(levels, temperature) +
    harmonic_oscillator(4401.213 - 2.0 * 121.336, temperature);
}

/// A rigid rotor with harmonic vibrations: the real molecule stretches and its
/// upper levels lie closer, so a hot gas takes up a little more heat than this,
/// methane 1.2 percent more at 900 K.
TEST(PropellantIdealGasTests, HeatCapacityComesFromTheEnergyLevels)
{
  const auto check = [](
    const auto& fluid,
    const auto& molecule,
    const std::vector<double>& temperatures)
  {
    for (const double temperature : temperatures)
    {
      SCOPED_TRACE(temperature);
      const PartitionFunction q {molecule(temperature)};
      EXPECT_RELATIVE(
        fluid.ideal_gas().heat_capacity(temperature),
        2.5 + q.first + q.second,
        temperature > 300.0 ? 1.3e-2 : 3.0e-3);
    }
  };
  check(oxygen(), oxygen_molecule, {60.0, 150.0, 300.0, 600.0, 1000.0});
  check(methane(), methane_molecule, {110.0, 200.0, 300.0, 500.0, 900.0});
  // c_p/R rises from 5/2 to 4 near 170 K and falls again to 7/2.
  check(
    parahydrogen(),
    parahydrogen_molecule,
    {15.0, 40.0, 80.0, 120.0, 170.0, 300.0, 700.0});
}

TEST(PropellantIdealGasTests, EnthalpyAndEntropyComeFromTheEnergyLevels)
{
  const auto check = [](
    const auto& fluid,
    const auto& molecule,
    const std::vector<double>& temperatures,
    const double tolerance)
  {
    const auto enthalpy = [&molecule](const double t)
    {
      return t * (2.5 + molecule(t).first);
    };
    const auto entropy = [&molecule](const double t)
    {
      const PartitionFunction q {molecule(t)};
      return 2.5 * std::log(t) + q.logarithm + q.first;
    };
    for (const double temperature : temperatures)
    {
      SCOPED_TRACE(temperature);
      const auto ideal = fluid.ideal_gas();
      EXPECT_RELATIVE(
        ideal.enthalpy(temperature),
        enthalpy(temperature) - enthalpy(datum_temperature),
        tolerance);
      EXPECT_RELATIVE(
        ideal.entropy(temperature),
        entropy(temperature) - entropy(datum_temperature),
        tolerance);
    }
  };
  check(oxygen(), oxygen_molecule, {60.0, 150.0, 600.0, 1000.0}, 4.0e-3);
  check(methane(), methane_molecule, {110.0, 200.0, 500.0, 900.0}, 8.0e-3);
  check(
    parahydrogen(),
    parahydrogen_molecule,
    {15.0, 60.0, 150.0, 700.0},
    6.0e-3);
}

//------------------------------------------------------------------------------
// The equation of state
//------------------------------------------------------------------------------

/// Maxwell's construction: the saturation pressure cuts equal areas from the
/// loop of the isotherm. Only the pressure is used, not the fugacity.
TEST(PropellantSaturationTests, VaporPressureCutsEqualAreas)
{
  for_each_fluid([](const auto& fluid)
  {
    const auto& residual {fluid.residual()};
    for (const double ratio : {0.75, 0.9, 0.98})
    {
      const double temperature {ratio * residual.critical_temperature()};
      const Saturation<double> phases {
        fluid.saturation_at_temperature(temperature)};
      const double molar_mass {fluid.molar_mass()};
      // p dv = -p / rho d(ln rho)
      const double work {integral(
        [&](const double logarithm)
        {
          const double density {std::exp(logarithm)};
          return residual.pressure(temperature, density / molar_mass) / density;
        },
        std::log(phases.vapor.density),
        std::log(phases.liquid.density),
        4000)};
      EXPECT_RELATIVE(
        work,
        phases.pressure *
          (1.0 / phases.vapor.density - 1.0 / phases.liquid.density),
        1.0e-9);
    }
  });
}

/// The ideal gas law with the first correction: A01 / rho is the second virial
/// coefficient. For the cubic it is b - c - a / (R T), and the temperature at
/// which it vanishes is that of Boyle.
TEST(PropellantEquationOfStateTests, SecondVirialCoefficientIsThatOfTheGas)
{
  const auto virial = [](const auto& fluid, const double temperature)
  {
    constexpr double density {1.0e-3};
    return fluid.residual().products(temperature, density).density / density;
  };
  const CubicFluid<double> cubic {cubic_methane()};
  const PengRobinson<double>& residual {cubic.residual()};
  constexpr double gas_constant {8.314462618};
  const double volume {gas_constant * 190.564 / 4.5992e6};
  const double b {0.0777960739 * volume};
  const double slope {
    0.37464 + 1.54226 * residual.acentric_factor() -
      0.26992 * std::pow(residual.acentric_factor(), 2)};
  for (const double temperature : {130.0, 190.564, 300.0, 800.0})
  {
    const double alpha {std::pow(
      1.0 + slope * (1.0 - std::sqrt(temperature / 190.564)),
      2)};
    const double a {
      0.4572355289 * volume * volume * 4.5992e6 * alpha};
    EXPECT_NEAR(
      virial(cubic, temperature),
      b - residual.translation() - a / (gas_constant * temperature),
      2.0e-6 * b);
  }
  // CoolProp 8.1.0, Bvirial of Oxygen, Methane and ParaHydrogen, cm^3/mol
  for (const auto& [temperature, oxygen_virial, methane_virial, para_virial] :
    std::vector<std::tuple<double, double, double, double>> {
      {150.0, -89.84343588, -180.4078231, 7.004768525},
      {300.0, -15.46786588, -42.21004927, 14.57167210},
      {600.0, 12.53366959, 8.145809754, 16.62490095}})
  {
    EXPECT_NEAR(1.0e6 * virial(oxygen(), temperature), oxygen_virial, 1.0e-3);
    EXPECT_NEAR(1.0e6 * virial(methane(), temperature), methane_virial, 1.0e-3);
    EXPECT_NEAR(
      1.0e6 * virial(parahydrogen(), temperature),
      para_virial,
      1.0e-3);
  }
}

TEST(PropellantEquationOfStateTests, ZeroDensityIsTheIdealGas)
{
  for_each_fluid([](const auto& fluid)
  {
    const ResidualProducts<double> products {
      fluid.residual().products(200.0, 0.0)};
    for (const double value : {
      products.value,
      products.density,
      products.density_density,
      products.temperature,
      products.temperature_temperature,
      products.density_temperature})
    {
      EXPECT_NEAR(value, 0.0, 1.0e-15);
    }
    EXPECT_EQ(fluid.residual().pressure(200.0, 0.0), 0.0);
  });
}

/// The three roots of the cubic obey Vieta: with z the untranslated ones their
/// sum is 1 - B, their product A B - B^2 - B^3 (4.4).
TEST(PengRobinsonTests, RootsObeyVieta)
{
  constexpr double gas_constant {8.314462618};
  const PengRobinson<double> cubic {150.0, 5.0e6, 0.1, -2.0e-6};
  const double volume {gas_constant * 150.0 / 5.0e6};
  const double slope {0.37464 + 0.154226 - 0.0026992};
  for (const double temperature : {90.0, 120.0, 140.0})
  {
    const double pressure {cubic.vapor_pressure(temperature)};
    const double thermal {gas_constant * temperature};
    const double b {0.077796073903888 * volume * pressure / thermal};
    const double a {
      0.457235528921382 * volume * volume * 5.0e6 * pressure *
        std::pow(1.0 + slope * (1.0 - std::sqrt(temperature / 150.0)), 2) /
        (thermal * thermal)};
    std::vector<double> roots {
      cubic.compressibility_roots(temperature, pressure)};
    ASSERT_EQ(roots.size(), 3u);
    EXPECT_LT(roots[0], roots[1]);
    EXPECT_LT(roots[1], roots[2]);
    for (double& root : roots)
    {
      root += -2.0e-6 * pressure / thermal;
    }
    EXPECT_NEAR(roots[0] + roots[1] + roots[2], 1.0 - b, 1.0e-14);
    EXPECT_NEAR(roots[0] * roots[1] * roots[2], b * (a - b - b * b), 1.0e-14);
    // equal fugacity, from the closed form of the untranslated equation
    const auto log_fugacity = [a, b](const double z)
    {
      constexpr double root {std::numbers::sqrt2};
      return z - 1.0 - std::log(z - b) - a / (2.0 * root * b) *
        std::log((z + (1.0 + root) * b) / (z + (1.0 - root) * b));
    };
    EXPECT_NEAR(log_fugacity(roots[0]), log_fugacity(roots[2]), 1.0e-12);
  }
}

/// Fluids with the same acentric factor are the same fluid in reduced
/// coordinates.
TEST(PengRobinsonTests, CorrespondingStatesHaveTheSameCompressibility)
{
  const PengRobinson<double> small {33.0, 1.3e6, 0.05, 0.0};
  const PengRobinson<double> large {600.0, 3.0e6, 0.05, 0.0};
  for (const double t : {0.6, 0.95})
  {
    EXPECT_RELATIVE(
      small.vapor_pressure(t * 33.0) / 1.3e6,
      large.vapor_pressure(t * 600.0) / 3.0e6,
      1.0e-12);
  }
  for (const double t : {0.8, 1.05, 3.0})
  {
    for (const double p : {0.1, 1.3, 20.0})
    {
      const std::vector<double> a {
        small.compressibility_roots(t * 33.0, p * 1.3e6)};
      const std::vector<double> b {
        large.compressibility_roots(t * 600.0, p * 3.0e6)};
      ASSERT_EQ(a.size(), b.size());
      for (std::size_t i {0}; i < a.size(); ++i)
      {
        EXPECT_RELATIVE(a[i], b[i], 1.0e-12);
      }
    }
  }
}

//------------------------------------------------------------------------------
// Caloric properties from densities alone
//------------------------------------------------------------------------------

/// (dh/dp)_T = v - T (dv/dT)_p and (ds/dp)_T = -(dv/dT)_p, integrated along an
/// isotherm with volumes from state().
template <typename Fluid>
void expect_caloric_properties_from_densities(
  const Fluid& fluid,
  const double temperature,
  const double from,
  const double to)
{
  SCOPED_TRACE(temperature);
  const double step {2.0e-3 * temperature};
  const auto volume = [&fluid](const double t, const double p)
  {
    return 1.0 / fluid.state(t, p).density;
  };
  const auto expansion = [&](const double p)
  {
    // fourth-order difference
    return (8.0 * (volume(temperature + step, p) -
        volume(temperature - step, p)) -
      (volume(temperature + 2.0 * step, p) -
        volume(temperature - 2.0 * step, p))) / (12.0 * step);
  };
  // in ln p
  const auto enthalpy_slope = [&](const double logarithm)
  {
    const double p {std::exp(logarithm)};
    return p * (volume(temperature, p) - temperature * expansion(p));
  };
  const auto entropy_slope = [&](const double logarithm)
  {
    const double p {std::exp(logarithm)};
    return -p * expansion(p);
  };
  const FluidState<double> first {fluid.state(temperature, from)};
  const FluidState<double> last {fluid.state(temperature, to)};
  const double heat_capacity {last.isobaric_heat_capacity};
  EXPECT_NEAR(
    last.specific_enthalpy - first.specific_enthalpy,
    integral(enthalpy_slope, std::log(from), std::log(to), 200),
    2.0e-6 * heat_capacity * temperature);
  EXPECT_NEAR(
    last.specific_entropy - first.specific_entropy,
    integral(entropy_slope, std::log(from), std::log(to), 200),
    2.0e-6 * heat_capacity);
}

TEST(PropellantCaloricTests, EnthalpyAndEntropyFollowFromDensitiesAlone)
{
  for_each_fluid([](const auto& fluid)
  {
    const double critical {fluid.residual().critical_temperature()};
    const double pressure {fluid.residual().critical_pressure()};
    // a liquid in a pump, the coolant, and a warm gas
    expect_caloric_properties_from_densities(
      fluid,
      0.7 * critical,
      0.3 * pressure,
      12.0 * pressure);
    expect_caloric_properties_from_densities(
      fluid,
      1.5 * critical,
      1.0e-3 * pressure,
      12.0 * pressure);
    expect_caloric_properties_from_densities(
      fluid,
      4.0 * critical,
      1.0e-3 * pressure,
      12.0 * pressure);
  });
  expect_caloric_properties_from_densities(
    rocket_propellant_1(),
    300.0,
    8.3e4,
    8.0e7);
  expect_caloric_properties_from_densities(
    rocket_propellant_1(),
    460.0,
    8.3e4,
    8.0e7);
}

/// w^2 = dp/drho along states of one entropy, which state_at_entropy() finds.
TEST(PropellantCaloricTests, SoundIsAnIsentropicCompression)
{
  const auto check = [](
    const auto& fluid,
    const double temperature,
    const double pressure)
  {
    const FluidState<double> state {fluid.state(temperature, pressure)};
    const double step {1.0e-3 * pressure};
    const double above {fluid.state_at_entropy(
      state.specific_entropy,
      pressure + step).density()};
    const double below {fluid.state_at_entropy(
      state.specific_entropy,
      pressure - step).density()};
    EXPECT_RELATIVE(
      state.speed_of_sound * state.speed_of_sound,
      2.0 * step / (above - below),
      1.0e-5);
  };
  for_each_fluid([&check](const auto& fluid)
  {
    const double critical {fluid.residual().critical_temperature()};
    const double pressure {fluid.residual().critical_pressure()};
    check(fluid, 0.6 * critical, 8.0 * pressure);
    check(fluid, 0.9 * critical, 0.2 * pressure);
    check(fluid, 1.2 * critical, 2.0 * pressure);
    check(fluid, 4.0 * critical, 5.0 * pressure);
  });
  check(rocket_propellant_1(), 290.0, 3.0e7);
  check(rocket_propellant_1(), 480.0, 9.0e7);
}

/// A gas that is throttled cools if attraction prevails. Oxygen and methane do
/// so at room temperature, hydrogen warms, and below about 200 K it cools too.
TEST(PropellantCaloricTests, ThrottledHydrogenWarmsAndTheOthersCool)
{
  const auto change = [](const auto& fluid, const double temperature)
  {
    const FluidState<double> bottle {fluid.state(temperature, 1.0e7)};
    return fluid.state_at_enthalpy(bottle.specific_enthalpy, atmosphere)
      .temperature() - temperature;
  };
  EXPECT_LT(change(oxygen(), 298.15), -15.0);
  EXPECT_LT(change(methane(), 298.15), -30.0);
  EXPECT_GT(change(parahydrogen(), 298.15), 1.0);
  EXPECT_LT(change(parahydrogen(), 80.0), -5.0);
  // For a small drop it is (T alpha - 1) / (rho c_p) dp.
  const auto expect_slope = [](const auto& fluid, const double temperature)
  {
    const FluidState<double> state {fluid.state(temperature, 5.0e6)};
    const double colder {fluid.state_at_enthalpy(
      state.specific_enthalpy,
      4.999e6).temperature()};
    const double warmer {fluid.state_at_enthalpy(
      state.specific_enthalpy,
      5.001e6).temperature()};
    EXPECT_NEAR(
      (warmer - colder) / 2.0e3,
      (temperature * state.volume_expansivity() - 1.0) /
        (state.density * state.isobaric_heat_capacity),
      1.0e-11);
  };
  expect_slope(oxygen(), 200.0);
  expect_slope(methane(), 300.0);
  expect_slope(parahydrogen(), 60.0);
  expect_slope(cubic_methane(), 300.0);
}

//------------------------------------------------------------------------------
// Two phases
//------------------------------------------------------------------------------

/// Boil at T_2, expand without losses to T_1 (into the two phases), condense at
/// T_1 to the entropy of the boiling liquid, compress back. The work is that of
/// Carnot, (T_2 - T_1) times the entropy taken up.
TEST(PropellantTwoPhaseTests, ACycleBetweenTwoTemperaturesIsCarnots)
{
  for_each_fluid([](const auto& fluid)
  {
    const double critical {fluid.residual().critical_temperature()};
    const Saturation<double> hot {
      fluid.saturation_at_temperature(0.85 * critical)};
    const Saturation<double> cold {
      fluid.saturation_at_temperature(0.6 * critical)};
    const EquilibriumState<double> expanded {fluid.state_at_entropy(
      hot.vapor.specific_entropy,
      cold.pressure)};
    const EquilibriumState<double> condensed {fluid.state_at_entropy(
      hot.liquid.specific_entropy,
      cold.pressure)};
    ASSERT_TRUE(expanded.is_two_phase());
    ASSERT_TRUE(condensed.is_two_phase());
    EXPECT_NEAR(expanded.temperature(), cold.temperature, 1.0e-8);
    EXPECT_GT(*expanded.vapor_quality(), *condensed.vapor_quality());
    EXPECT_THROW(expanded.single_phase(), Error::TwoPhase);
    const double work {
      hot.latent_heat() -
        (expanded.specific_enthalpy() - condensed.specific_enthalpy())};
    const double entropy {
      hot.vapor.specific_entropy - hot.liquid.specific_entropy};
    EXPECT_RELATIVE(
      work,
      (hot.temperature - cold.temperature) * entropy,
      1.0e-9);
  });
}

/// The boiling points and heats of vaporization at one atmosphere. Sutton
/// Table 7-1 has 90.2 K and 213 kJ/kg for oxygen; CoolProp 8.1.0 gives 90.1878
/// K and 213.056 kJ/kg, 111.6672 K and 510.828 kJ/kg, 20.27125 K and 446.066
/// kJ/kg.
TEST(PropellantTwoPhaseTests, BoilingAtOneAtmosphereIsAsMeasured)
{
  const auto check = [](
    const auto& fluid,
    const double temperature,
    const double latent_heat)
  {
    const Saturation<double> boiling {
      fluid.saturation_at_pressure(atmosphere)};
    EXPECT_NEAR(boiling.temperature, temperature, 1.0e-4);
    EXPECT_RELATIVE(boiling.latent_heat(), latent_heat, 2.0e-6);
    // half of it boiled by heating the liquid
    const EquilibriumState<double> half {heat(
      fluid,
      EquilibriumState<double> {boiling.liquid},
      0.5 * latent_heat,
      atmosphere)};
    ASSERT_TRUE(half.is_two_phase());
    EXPECT_NEAR(*half.vapor_quality(), 0.5, 1.0e-5);
    // nearly all of the volume is vapor
    EXPECT_RELATIVE(half.density(), 2.0 * boiling.vapor.density, 0.03);
  };
  check(oxygen(), 90.18780788, 213055.93816);
  check(methane(), 111.66720547, 510828.31123);
  check(parahydrogen(), 20.27125066, 446066.07244);
}

/// A liquid can be compressed until it freezes, and then it is refused; the
/// enthalpy at the end of an ideal compression is still given (8).
TEST(PropellantTwoPhaseTests, ALiquidAboveItsMeltingLineIsRefused)
{
  for_each_fluid([](const auto& fluid)
  {
    const double temperature {1.02 * fluid.limits().lowest_temperature};
    const double melting {fluid.melting_pressure(temperature)};
    ASSERT_LT(1.01 * melting, fluid.limits().highest_pressure);
    const FluidState<double> liquid {fluid.state(temperature, 0.99 * melting)};
    EXPECT_EQ(liquid.phase, Phase::Liquid);
    try
    {
      fluid.state(temperature, 1.01 * melting);
      FAIL() << "a solid was returned as a fluid";
    }
    catch (const Error::Solid& error)
    {
      EXPECT_EQ(error.temperature, temperature);
      EXPECT_EQ(error.melting_pressure, melting);
    }
    // Compressing on, the enthalpy grows by v dp.
    const double higher {1.2 * melting};
    EXPECT_THROW(
      fluid.state_at_entropy(liquid.specific_entropy, higher),
      Error::Solid);
    EXPECT_RELATIVE(
      fluid.isentropic_enthalpy(liquid.specific_entropy, higher) -
        liquid.specific_enthalpy,
      (higher - liquid.pressure) / liquid.density,
      5.0e-3);
  });
}

//------------------------------------------------------------------------------
// Pumps
//------------------------------------------------------------------------------

/// What a pump loses stays in the propellant: at the outlet pressure the losses
/// raise the temperature by loss over c_p. Between the states of an ideal and a
/// real pump the entropy grows by the integral of dh/T.
TEST(PropellantProcessTests, LossesHeatThePropellant)
{
  const auto check = [](
    const auto& fluid,
    const double temperature,
    const double inlet_pressure,
    const double outlet_pressure,
    const double efficiency)
  {
    const FluidState<double> inlet {fluid.state(temperature, inlet_pressure)};
    const Compression<double> real {
      compress(fluid, inlet, outlet_pressure, efficiency)};
    const Compression<double> ideal {
      compress(fluid, inlet, outlet_pressure, 1.0)};
    EXPECT_RELATIVE(
      real.enthalpy_rise * efficiency,
      ideal.enthalpy_rise,
      1.0e-14);
    EXPECT_RELATIVE(
      ideal.outlet.specific_entropy(),
      inlet.specific_entropy,
      1.0e-9);
    // ideal work is the integral of v dp, by the densities of the isentrope
    const double work {integral(
      [&](const double pressure)
      {
        return 1.0 / fluid.state_at_entropy(
          inlet.specific_entropy,
          pressure).density();
      },
      inlet_pressure,
      outlet_pressure,
      200)};
    EXPECT_RELATIVE(ideal.enthalpy_rise, work, 1.0e-6);
    const double lost {real.enthalpy_rise - ideal.enthalpy_rise};
    const double from {ideal.outlet.specific_enthalpy()};
    const double entropy {integral(
      [&](const double enthalpy)
      {
        return 1.0 / fluid.state_at_enthalpy(
          enthalpy,
          outlet_pressure).temperature();
      },
      from,
      from + lost,
      20)};
    EXPECT_RELATIVE(
      real.outlet.specific_entropy() - inlet.specific_entropy,
      entropy,
      1.0e-6);
    EXPECT_GT(real.outlet.temperature(), ideal.outlet.temperature());
  };
  check(oxygen(), 92.0, 4.0e5, 7.0e7, 0.7);
  check(methane(), 115.0, 4.0e5, 8.0e7, 0.7);
  check(parahydrogen(), 21.0, 3.0e5, 3.0e7, 0.75);
  check(parahydrogen(), 80.0, 5.0e5, 4.0e6, 0.8);
  check(cubic_methane(), 115.0, 4.0e5, 5.0e7, 0.7);
  check(rocket_propellant_1(), 290.0, 3.0e5, 6.0e7, 0.6);
}

TEST(PropellantProcessTests, ImpossibleProcessesAreRefused)
{
  const auto fluid = oxygen();
  const FluidState<double> inlet {fluid.state(92.0, 4.0e5)};
  for (const double efficiency : {0.0, -0.5, 1.0001, nan_value})
  {
    EXPECT_THROW(
      compress(fluid, inlet, 1.0e7, efficiency),
      Error::InvalidArgument);
  }
  EXPECT_THROW(compress(fluid, inlet, 3.9e5, 0.7), Error::InvalidArgument);
  EXPECT_THROW(
    compress(fluid, inlet, nan_value, 0.7),
    Error::InvalidArgument);
  EXPECT_THROW(
    compress(fluid, inlet, 9.0e7, 0.7),
    Error::PressureOutOfRange);
  const EquilibriumState<double> start {inlet};
  EXPECT_THROW(heat(fluid, start, nan_value, 4.0e5), Error::InvalidArgument);
  EXPECT_THROW(heat(fluid, start, 1.0e7, 4.0e5), Error::OutOfReach);
}

//------------------------------------------------------------------------------
// Transport
//------------------------------------------------------------------------------

/// Viscosity in Pa s of a dilute gas of molecules with a Lennard-Jones
/// potential, by Chapman and Enskog, with the collision integral of Neufeld,
/// Janzen and Aziz (J. Chem. Phys. 57, 1100, 1972) without its small
/// oscillating term. Mass in kg/mol, diameter in m, well depth over k in K.
double kinetic_viscosity(
  const double temperature,
  const double molar_mass,
  const double diameter,
  const double well_depth)
{
  constexpr double boltzmann {1.380649e-23};
  constexpr double avogadro {6.02214076e23};
  const double reduced {temperature / well_depth};
  const double collision_integral {
    1.16145 * std::pow(reduced, -0.14874) +
    0.52487 * std::exp(-0.77320 * reduced) +
    2.16178 * std::exp(-2.43787 * reduced)};
  return 5.0 / 16.0 * std::sqrt(
    std::numbers::pi * molar_mass / avogadro * boltzmann * temperature) /
    (std::numbers::pi * diameter * diameter * collision_integral);
}

/// The potentials are those of the file gri30.yaml of Cantera 3.2.0, which were
/// fitted to other measurements than the correlations.
TEST(PropellantTransportTests, DiluteViscosityIsThatOfKineticTheory)
{
  for (const double temperature : {200.0, 300.0, 500.0, 900.0})
  {
    SCOPED_TRACE(temperature);
    EXPECT_RELATIVE(
      oxygen_viscosity(temperature, 0.0),
      kinetic_viscosity(temperature, 0.0319988, 3.458e-10, 107.4),
      0.05);
    EXPECT_RELATIVE(
      methane_viscosity(temperature, 0.0),
      kinetic_viscosity(temperature, 0.0160428, 3.746e-10, 141.4),
      0.05);
    EXPECT_RELATIVE(
      hydrogen_viscosity(temperature, 0.0),
      kinetic_viscosity(temperature, 0.00201588, 2.92e-10, 38.0),
      0.05);
  }
}

/// CoolProp 8.1.0, PropsSI at T in K and p in Pa: density, enthalpy and entropy
/// from the datum of the note, c_v, c_p, speed of sound, viscosity and
/// conductivity in SI. For methane it rounds the critical temperature in the
/// viscosity and has another viscosity in the enhancement of the conductivity.
TEST(PropellantComparisonTests, CoolPropAgreesAtOtherStatesThanInRust)
{
  struct Row
  {
    double temperature;
    double pressure;
    double density;
    double enthalpy;
    double entropy;
    double isochoric;
    double isobaric;
    double sound;
    double viscosity;
    double conductivity;
  };
  const auto check = [](
    const auto& fluid,
    const std::vector<Row>& rows,
    const double caloric,
    const double viscous,
    const double conductive)
  {
    for (const Row& row : rows)
    {
      SCOPED_TRACE(row.temperature);
      const FluidState<double> state {
        fluid.state(row.temperature, row.pressure)};
      EXPECT_RELATIVE(state.density, row.density, 1.0e-9);
      EXPECT_NEAR(
        state.specific_enthalpy,
        row.enthalpy,
        caloric * row.isobaric * row.temperature);
      EXPECT_NEAR(
        state.specific_entropy,
        row.entropy,
        caloric * row.isobaric);
      EXPECT_RELATIVE(state.isochoric_heat_capacity, row.isochoric, caloric);
      EXPECT_RELATIVE(state.isobaric_heat_capacity, row.isobaric, caloric);
      EXPECT_RELATIVE(state.speed_of_sound, row.sound, caloric);
      const TransportProperties<double> transport {
        fluid.transport_properties(state)};
      EXPECT_RELATIVE(transport.dynamic_viscosity, row.viscosity, viscous);
      EXPECT_RELATIVE(
        transport.thermal_conductivity,
        row.conductivity,
        conductive);
    }
  };
  // CoolProp writes the ideal gas of oxygen in other terms.
  check(
    oxygen(),
    {
      {70.0, 3.0e6, 1241.244294, -436882.1714, -3901.131727, 1021.795471,
        1671.929471, 1075.377146, 3.813507561e-4, 0.181226358},
      {135.0, 3.5e7, 1027.9485, -313623.0215, -2934.846915, 861.768427,
        1594.145612, 797.5904924, 1.173458126e-4, 0.1251440706},
      {240.0, 1.5e7, 292.8786311, -109421.9406, -1674.504618, 714.1186968,
        1475.848818, 313.7008083, 2.415237176e-5, 0.03512835113}},
    1.0e-5,
    1.0e-7,
    1.0e-4);
  check(
    methane(),
    {
      {120.0, 5.5e7, 450.7940175, -797070.4744, -6777.085538, 2143.994218,
        3202.191117, 1659.977612, 1.672608132e-4, 0.2247772352},
      {230.0, 8.0e6, 108.0063637, -313653.147, -3362.983987, 1853.609924,
        4960.449645, 353.137172, 1.303595511e-5, 0.04450728593},
      {800.0, 2.5e7, 55.69812496, 1536584.625, -9.225571806, 3453.052159,
        4067.553367, 760.4887984, 2.512232187e-5, 0.1394298132}},
    1.0e-9,
    4.0e-5,
    1.0e-2);
  check(
    parahydrogen(),
    {
      {24.0, 2.0e6, 69.08292279, -4372449.373, -55422.06156, 5978.960407,
        10971.91104, 1106.242022, 1.171969504e-5, 0.1063971532},
      {60.0, 4.0e7, 74.85210351, -3639222.656, -50220.09957, 7497.526967,
        11834.77919, 1737.036561, 1.295165315e-5, 0.236778587},
      {420.0, 6.0e6, 3.370698632, 1823033.05, -11833.96042, 10446.51852,
        14607.62175, 1599.320301, 1.130273592e-5, 0.2412326976}},
    1.0e-9,
    1.0e-7,
    1.0e-4);
}

//------------------------------------------------------------------------------
// What is refused, and single precision
//------------------------------------------------------------------------------

TEST(PropellantRefusalTests, StatesOutsideTheRange)
{
  for_each_fluid([](const auto& fluid)
  {
    const FluidLimits<double> limits {fluid.limits()};
    for (const double temperature : {
      0.99 * limits.lowest_temperature,
      1.01 * limits.highest_temperature,
      0.0,
      -1.0,
      nan_value,
      infinity})
    {
      EXPECT_THROW(
        fluid.state(temperature, atmosphere),
        Error::TemperatureOutOfRange);
    }
    for (const double pressure : {0.0, -atmosphere, nan_value})
    {
      EXPECT_THROW(fluid.state(300.0, pressure), Error::InvalidArgument);
      EXPECT_THROW(
        fluid.state_at_enthalpy(0.0, pressure),
        Error::InvalidArgument);
      EXPECT_THROW(
        fluid.saturation_at_pressure(pressure),
        Error::InvalidArgument);
    }
    for (const double pressure : {1.01 * limits.highest_pressure, infinity})
    {
      EXPECT_THROW(fluid.state(300.0, pressure), Error::PressureOutOfRange);
      EXPECT_THROW(
        fluid.state_at_entropy(0.0, pressure),
        Error::PressureOutOfRange);
    }
    for (const double target : {-1.0e9, 1.0e9, nan_value})
    {
      EXPECT_THROW(
        fluid.state_at_enthalpy(target, atmosphere),
        Error::OutOfReach);
      EXPECT_THROW(
        fluid.state_at_entropy(target, atmosphere),
        Error::OutOfReach);
    }
    const double critical {fluid.residual().critical_temperature()};
    for (const double temperature : {critical, 1.1 * critical, nan_value})
    {
      EXPECT_THROW(
        fluid.vapor_pressure(temperature),
        std::invalid_argument);
    }
  });
}

/// The critical point of the fitted equation of oxygen lies above the published
/// one. Between the two an isobar still jumps, and no state has a value inside
/// the jump (9).
TEST(PropellantRefusalTests, AnEnthalpyInsideAJump)
{
  const auto fluid = oxygen();
  const double pressure {5.0430e6 * (1.0 + 1.0e-6)};
  const double low {fluid.state(154.58, pressure).specific_enthalpy};
  const double high {fluid.state(154.583, pressure).specific_enthalpy};
  int refused {0};
  for (int i {1}; i < 40; ++i)
  {
    const double target {low + i / 40.0 * (high - low)};
    try
    {
      EXPECT_NEAR(
        fluid.state_at_enthalpy(target, pressure).specific_enthalpy(),
        target,
        1.0e-4 * 259.84 * 154.58);
    }
    catch (const Error::NearCriticalPoint&)
    {
      ++refused;
    }
  }
  EXPECT_GT(refused, 20);
}

TEST(PropellantRefusalTests, FluidsThatCannotBe)
{
  const auto cubic = [](
    const double temperature,
    const double pressure,
    const double acentric_factor,
    const double translation)
  {
    return PengRobinson<double> {
      temperature,
      pressure,
      acentric_factor,
      translation};
  };
  EXPECT_NO_THROW(cubic(150.0, 5.0e6, 0.02, 0.0));
  EXPECT_THROW(cubic(0.0, 5.0e6, 0.02, 0.0), Error::InvalidConstant);
  EXPECT_THROW(cubic(150.0, infinity, 0.02, 0.0), Error::InvalidConstant);
  EXPECT_THROW(cubic(150.0, 5.0e6, -0.3, 0.0), Error::InvalidConstant);
  EXPECT_THROW(cubic(150.0, 5.0e6, 0.02, 3.0e-5), Error::InvalidConstant);

  const CompressedLiquidConstants<double> good {
    rocket_propellant_1().constants()};
  CompressedLiquidConstants<double> bad {good};
  bad.limits.highest_temperature = 550.0;
  EXPECT_THROW(CompressedLiquid<double> {bad}, Error::InvalidConstant);
  bad = good;
  bad.tait_factor = 4.0;
  bad.heat_capacity = {1.0e9, 0.0};
  EXPECT_THROW(CompressedLiquid<double> {bad}, Error::InvalidConstant);

  // A saturation line cannot be found from a guess of two equal phases.
  const MultiparameterResidual<double> ideal {
    150.0, 5.0e6, 1.3e4, 8.314, {{-1.0, 1.0, 1.0, 0}}, {}, {}};
  EXPECT_THROW(
    ideal.saturated_molar_densities(100.0),
    Error::DidNotConverge);
}

TEST(PropellantRefusalTests, ABoilingKerosene)
{
  const auto fluid = rocket_propellant_1();
  const double boiling {fluid.vapor_pressure(480.0)};
  EXPECT_NO_THROW(fluid.state(480.0, 1.001 * boiling));
  EXPECT_THROW(
    fluid.state(480.0, 0.999 * boiling),
    Error::BelowVaporPressure);
  EXPECT_THROW(fluid.state(495.0, 1.0e6), Error::TemperatureOutOfRange);
}

TEST(PropellantPrecisionTests, SinglePrecisionKeepsFiveDigits)
{
  const auto check = [](const auto& single, const auto& twice)
  {
    const double critical {twice.residual().critical_temperature()};
    const double pressure {twice.residual().critical_pressure()};
    for (const double t : {0.6, 0.9, 1.3, 4.0})
    {
      for (const double p : {0.02, 1.5, 12.0})
      {
        const FluidState<float> found {single.state(
          static_cast<float>(t * critical),
          static_cast<float>(p * pressure))};
        const FluidState<double> expected {
          twice.state(t * critical, p * pressure)};
        EXPECT_EQ(found.phase, expected.phase);
        EXPECT_RELATIVE(found.density, expected.density, 2.0e-5);
        EXPECT_RELATIVE(
          found.speed_of_sound,
          expected.speed_of_sound,
          2.0e-4);
        // and back
        EXPECT_RELATIVE(
          single.state_at_enthalpy(
            found.specific_enthalpy,
            found.pressure).temperature(),
          t * critical,
          2.0e-5);
      }
    }
  };
  check(oxygen<float>(), oxygen());
  check(methane<float>(), methane());
  check(parahydrogen<float>(), parahydrogen());
  check(cubic_oxygen<float>(), cubic_oxygen());
  check(cubic_methane<float>(), cubic_methane());
  check(cubic_parahydrogen<float>(), cubic_parahydrogen());
  // The root of the cubic is 1e-5 in a cold liquid, and rounding a large part
  // of it.
  const CubicFluid<float> single {cubic_oxygen<float>()};
  const CubicFluid<double> twice {cubic_oxygen()};
  for (int i {0}; i < 500; ++i)
  {
    const double temperature {55.0 + 0.02 * i};
    EXPECT_RELATIVE(
      single.state(static_cast<float>(temperature), 2.0e6f).density,
      twice.state(temperature, 2.0e6).density,
      1.0e-5);
  }
  const FluidState<float> kerosene {
    rocket_propellant_1<float>().state(300.0f, 2.0e7f)};
  EXPECT_RELATIVE(
    kerosene.density,
    rocket_propellant_1().state(300.0, 2.0e7).density,
    1.0e-6);
}

} // namespace LiquidRocketEnginePropellants
} // namespace GoogleUnitTests
