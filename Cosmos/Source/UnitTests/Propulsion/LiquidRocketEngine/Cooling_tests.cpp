//------------------------------------------------------------------------------
/// \file Cooling_tests.cpp
/// \brief The cooled wall against the physics it stands for.
///
/// Derivation: documents/derivations/RegenerativeCooling.md; an equation number
/// in parentheses is one of that note. The Rust twin is tested with a liquid of
/// constant properties and against a separate solution for methane. The
/// questions here are others: a perfect gas as the coolant has to follow
/// Fanno's line, an isentropic nozzle and the equations for its Mach number;
/// answers that are chosen first have to come back; a change of the units must
/// not matter; a mirrored chamber must give the mirrored answer.
//------------------------------------------------------------------------------
#include "Propulsion/LiquidRocketEngine/Cooling/AdiabaticWall.h"
#include "Propulsion/LiquidRocketEngine/Cooling/Bartz.h"
#include "Propulsion/LiquidRocketEngine/Cooling/ChannelFlow.h"
#include "Propulsion/LiquidRocketEngine/Cooling/CoolingError.h"
#include "Propulsion/LiquidRocketEngine/Cooling/CoolingJacket.h"
#include "Propulsion/LiquidRocketEngine/Cooling/FilmCooling.h"
#include "Propulsion/LiquidRocketEngine/Cooling/Fin.h"
#include "Propulsion/LiquidRocketEngine/Cooling/GasRadiation.h"
#include "Propulsion/LiquidRocketEngine/Cooling/GasSide.h"
#include "Propulsion/LiquidRocketEngine/Cooling/GasTransport.h"
#include "Propulsion/LiquidRocketEngine/Cooling/GasTransportData.h"
#include "Propulsion/LiquidRocketEngine/Cooling/RadiationCooling.h"
#include "Propulsion/LiquidRocketEngine/Cooling/WallBalance.h"
#include "Propulsion/LiquidRocketEngine/Cooling/WallConduction.h"
#include "Propulsion/LiquidRocketEngine/Cooling/WallProfile.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Substances.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

using namespace Propulsion::LiquidRocketEngine;
using namespace Propulsion::LiquidRocketEngine::Cooling;

using Propellants::EquilibriumState;
using Propellants::FluidState;
using Propellants::Phase;
using Propellants::PropellantError;
using Propellants::TransportProperties;
using Propulsion::SolidRocketMotor::area_ratio_at_mach;
using Propulsion::SolidRocketMotor::static_to_stagnation_pressure_ratio;
using ThrustChamber::ChamberGeometry;
using ThrustChamber::subsonic_mach_at_area_ratio;
using Thermochemistry::Species;

namespace GoogleUnitTests
{
namespace LiquidRocketEngineCooling
{

using Error = CoolingError<double>;

constexpr double pi {std::numbers::pi};
constexpr double degree {pi / 180.0};
constexpr double nan_value {std::numeric_limits<double>::quiet_NaN()};

#define EXPECT_RELATIVE(computed, expected, tolerance) \
  EXPECT_NEAR(computed, expected, (tolerance) * std::abs(expected))

/// The name of the input that `call` refuses, or nothing.
template <typename Call>
std::string refused(Call&& call)
{
  try
  {
    call();
  }
  catch (const Error::InvalidInput& error)
  {
    return error.name;
  }
  return "";
}

/// One classical Runge-Kutta step of y' = f(x, y).
template <std::size_t N, typename Slope>
std::array<double, N> runge_kutta_step(
  Slope&& slope,
  const double x,
  const std::array<double, N>& y,
  const double step)
{
  const auto moved = [&y](const std::array<double, N>& k, const double by)
  {
    std::array<double, N> result {y};
    for (std::size_t i {0}; i < N; ++i)
    {
      result[i] += by * k[i];
    }
    return result;
  };
  const auto k_1 = slope(x, y);
  const auto k_2 = slope(x + step / 2.0, moved(k_1, step / 2.0));
  const auto k_3 = slope(x + step / 2.0, moved(k_2, step / 2.0));
  const auto k_4 = slope(x + step, moved(k_3, step));
  std::array<double, N> result {y};
  for (std::size_t i {0}; i < N; ++i)
  {
    result[i] += step / 6.0 * (k_1[i] + 2.0 * k_2[i] + 2.0 * k_3[i] + k_4[i]);
  }
  return result;
}

template <std::size_t N, typename Slope>
std::array<double, N> integrate(
  Slope&& slope,
  std::array<double, N> y,
  const double end,
  const int steps)
{
  for (int i {0}; i < steps; ++i)
  {
    y = runge_kutta_step(slope, end * i / steps, y, end / steps);
  }
  return y;
}

/// A coolant whose flow has closed solutions.
template <std::floating_point Field = double>
struct PerfectGas
{
  Field gas_constant {static_cast<Field>(500)}; // J/(kg K)
  Field heat_capacity_ratio {static_cast<Field>(1.4)};
  Field dynamic_viscosity {static_cast<Field>(1.0e-5)};
  Field thermal_conductivity {static_cast<Field>(0.025)};
  Field highest_temperature {static_cast<Field>(5000)};

  Field heat_capacity() const
  {
    return heat_capacity_ratio * gas_constant /
      (heat_capacity_ratio - static_cast<Field>(1));
  }

  FluidState<Field> state(const Field temperature, const Field pressure) const
  {
    if (!(temperature <= highest_temperature))
    {
      throw typename PropellantError<Field>::TemperatureOutOfRange {
        temperature, static_cast<Field>(1), highest_temperature};
    }
    const Field c_p {heat_capacity()};
    return {
      Phase::Supercritical,
      temperature,
      pressure,
      pressure / (gas_constant * temperature),
      (c_p - gas_constant) * temperature,
      c_p * temperature,
      c_p * std::log(temperature) - gas_constant * std::log(pressure),
      c_p - gas_constant,
      c_p,
      std::sqrt(heat_capacity_ratio * gas_constant * temperature),
      gas_constant * temperature,
      pressure / temperature};
  }

  EquilibriumState<Field> state_at_enthalpy(
    const Field enthalpy,
    const Field pressure) const
  {
    return EquilibriumState<Field> {
      state(enthalpy / heat_capacity(), pressure)};
  }

  EquilibriumState<Field> state_at_entropy(
    const Field entropy,
    const Field pressure) const
  {
    return EquilibriumState<Field> {state(
      std::exp((entropy + gas_constant * std::log(pressure)) / heat_capacity()),
      pressure)};
  }

  Field isentropic_enthalpy(const Field entropy, const Field pressure) const
  {
    return state_at_entropy(entropy, pressure).specific_enthalpy();
  }

  Field vapor_pressure(const Field temperature) const
  {
    throw typename PropellantError<Field>::TemperatureOutOfRange {
      temperature, static_cast<Field>(1), static_cast<Field>(2)};
  }

  TransportProperties<Field> transport_properties(
    const FluidState<Field>&) const
  {
    return {dynamic_viscosity, thermal_conductivity};
  }
};

static_assert(Propellants::Propellant<PerfectGas<double>, double>);

/// Of one conductivity from nearly zero to 6000 K.
WallConductivity<double> metal(const double conductivity)
{
  return WallConductivity<double> {{
    {1.0, conductivity}, {6000.0, conductivity}}};
}

/// A tube of 60 mm radius and this length with 100 channels of 2 mm by 2 mm and
/// a wall of 1 mm, in a gas that is the same everywhere.
struct Tube
{
  Tube(
    const double length,
    const std::size_t panels,
    const double gas_coefficient,
    const CoolantCorrelation<double>& correlation
    ):
    profile{points(length, panels)},
    jacket{
      profile,
      std::vector<ChannelSection<double>>(
        panels + 1,
        {2.0e-3, 2.0e-3, 1.0e-3, 1.0}),
      100,
      5.0e-6,
      metal(300.0),
      correlation},
    gas{std::vector<PrescribedGasStation<double>>(
      panels + 1,
      {gas_coefficient, 3000.0, 0.0, 5.0e6})}
  {}

  static std::vector<WallProfile<double>::Point> points(
    const double length,
    const std::size_t panels)
  {
    std::vector<WallProfile<double>::Point> result {};
    for (std::size_t i {0}; i <= panels; ++i)
    {
      result.push_back({
        -1.0 + length * static_cast<double>(i) / static_cast<double>(panels),
        0.06});
    }
    return result;
  }

  WallProfile<double> profile;
  CoolingJacket<double> jacket;
  PrescribedGasSide<double> gas;
};

ChamberGeometry<double> chamber_of(const double throat_radius)
{
  return {pi * throat_radius * throat_radius, 2.5, 30.0 * degree, 0.1};
}

/// An 80 % bell of area ratio 20 with Rao's arcs.
Nozzle::BellContour<double> bell_of(const double throat_radius)
{
  return Nozzle::BellContour<double> {{
    throat_radius, 20.0, 0.8, 30.0 * degree, 9.0 * degree, 30.0 * degree, 1.5,
    0.382}};
}

/// Burnt oxygen and methane of 100 bar, rounded.
NozzleGas<double> burnt_gas()
{
  return {3600.0, 1.0e7, 1800.0, 1.15, 1.05e-4, 2300.0, 0.63, 0.66};
}

BartzCorrelation<double> bartz()
{
  return {burnt_gas(), 0.05, 0.047, 1.0};
}

//------------------------------------------------------------------------------
// Burnt gas
//------------------------------------------------------------------------------

/// (3.1) says where the kinetic energy goes: of u^2 / 2 the share r comes back.
/// Velocity and heat capacity from the speed of sound and the gas constant.
TEST(AdiabaticWallTests, WallKeepsAShareOfTheKineticEnergy)
{
  for (const double gamma : {1.05, 1.15, 1.4})
  {
    for (const double mach : {0.1, 1.0, 2.7, 5.0})
    {
      const double gas_constant {370.0};
      const double heat_capacity {gamma * gas_constant / (gamma - 1.0)};
      const double temperature {1700.0};
      const double velocity {
        mach * std::sqrt(gamma * gas_constant * temperature)};
      const double kinetic {velocity * velocity / 2.0};
      const double recovery {recovery_factor(0.7)};
      EXPECT_RELATIVE(recovery * recovery * recovery, 0.7, 1.0e-15);
      EXPECT_RELATIVE(
        adiabatic_wall_temperature(
          temperature + kinetic / heat_capacity,
          gamma,
          mach,
          recovery),
        temperature + recovery * kinetic / heat_capacity,
        1.0e-14);
    }
  }
}

double viscosity_of(const Species species, const double temperature)
{
  double x[Thermochemistry::SPECIES_COUNT] {};
  x[Thermochemistry::index(species)] = 1.0;
  return gas_transport_properties(temperature, x).dynamic_viscosity;
}

/// NASA's fits against the reference correlations of the pure gases, as
/// CoolProp 8.1.0 gives them at 1 kPa. A mix-up of species, unit or interval
/// would be a factor. The conductivities agree within 7 percent only.
TEST(GasTransportTests, PureGasesAgreeWithReferenceCorrelations)
{
  struct Reference
  {
    Species species;
    double temperature;
    double viscosity;
    double conductivity;
  };
  const std::vector<Reference> references {
    {Species::Nitrogen, 600.0, 2.94158e-5, 0.0450897},
    {Species::Nitrogen, 1000.0, 4.14687e-5, 0.0693939},
    {Species::Water, 600.0, 2.14333e-5, 0.0462775},
    {Species::Water, 1000.0, 3.76108e-5, 0.0958053},
    {Species::CarbonDioxide, 600.0, 2.78638e-5, 0.0409254},
    {Species::CarbonDioxide, 1000.0, 4.11762e-5, 0.0707525},
    {Species::Oxygen, 600.0, 3.47127e-5, 0.0476404},
    {Species::Oxygen, 1000.0, 4.91066e-5, 0.0715322},
    {Species::Hydrogen, 600.0, 1.44674e-5, 0.3089506},
    {Species::Hydrogen, 1000.0, 2.07260e-5, 0.4603162},
    {Species::Methane, 600.0, 1.93433e-5, 0.0889029},
    {Species::Methane, 1000.0, 2.77553e-5, 0.1783646}};
  for (const Reference& reference : references)
  {
    double x[Thermochemistry::SPECIES_COUNT] {};
    x[Thermochemistry::index(reference.species)] = 1.0;
    const GasTransport<double> found {
      gas_transport_properties(reference.temperature, x)};
    EXPECT_RELATIVE(found.dynamic_viscosity, reference.viscosity, 0.01);
    EXPECT_RELATIVE(
      found.frozen_thermal_conductivity, reference.conductivity, 0.07);
    EXPECT_EQ(found.covered_mole_fraction, 1.0);
  }
}

/// The two intervals of a fit meet. A mistyped coefficient would open a gap.
TEST(GasTransportTests, FitsAreContinuous)
{
  int count {0};
  for (const auto& fit : TRANSPORT_FITS)
  {
    if (!fit)
    {
      continue;
    }
    ++count;
    for (const PropertyFit& property : {fit->viscosity, fit->conductivity})
    {
      const double boundary {property.boundary};
      EXPECT_RELATIVE(
        evaluate(property, std::nextafter(boundary, 0.0)),
        evaluate(property, boundary),
        0.01);
    }
  }
  EXPECT_EQ(count, 18);
}

/// The kinetic theory behind (2.2): x_i mu_i / sum_j x_j phi_ij needs
/// phi_ij / phi_ji = mu_i M_j / (mu_j M_i), and phi of one half and one half of
/// the same gas is one. Seen from outside: in a mixture of two gases the loss
/// of each by a trace of the other is phi. Differences of the mixture give it.
TEST(GasTransportTests, TracesShowTheInteractionOfAPair)
{
  const double temperature {1800.0};
  const double trace {1.0e-5};
  const auto mixture = [&](const Species most, const Species little)
  {
    double x[Thermochemistry::SPECIES_COUNT] {};
    x[Thermochemistry::index(most)] = 1.0 - trace;
    x[Thermochemistry::index(little)] = trace;
    return gas_transport_properties(temperature, x).dynamic_viscosity;
  };
  // mu = mu_a (1 - e phi_ab) + mu_b e / phi_ba + O(e^2)
  const double mu_a {viscosity_of(Species::Hydrogen, temperature)};
  const double mu_b {viscosity_of(Species::CarbonDioxide, temperature)};
  const double slope_a {
    (mixture(Species::Hydrogen, Species::CarbonDioxide) / mu_a - 1.0) / trace};
  const double slope_b {
    (mixture(Species::CarbonDioxide, Species::Hydrogen) / mu_b - 1.0) / trace};
  const double exchange {mu_a * 44.0095 / (mu_b * 2.01588)};
  // phi_ba = phi_ab / exchange; two equations for the one unknown.
  const auto phi_from = [](const double slope, const double g)
  {
    // slope = g / phi - phi
    return (-slope + std::sqrt(slope * slope + 4.0 * g)) / 2.0;
  };
  const double phi_ab {phi_from(slope_a, mu_b / mu_a * exchange)};
  const double phi_ba {phi_from(slope_b, mu_a / mu_b / exchange)};
  EXPECT_RELATIVE(phi_ab, phi_ba * exchange, 2.0e-3);
  EXPECT_GT(phi_ab, 1.0);
  EXPECT_LT(phi_ba, 1.0);
}

/// Nitrogen and carbon monoxide have the same mass to 1e-4 and share their
/// fits, so mixing them must do nothing: phi and psi of equal gases are one.
TEST(GasTransportTests, TwinsDoNotNoticeEachOther)
{
  double x[Thermochemistry::SPECIES_COUNT] {};
  x[Thermochemistry::index(Species::Nitrogen)] = 1.0;
  const auto pure = gas_transport_properties(1500.0, x);
  x[Thermochemistry::index(Species::Nitrogen)] = 0.45;
  x[Thermochemistry::index(Species::CarbonMonoxide)] = 0.55;
  const auto mixed = gas_transport_properties(1500.0, x);
  EXPECT_RELATIVE(mixed.dynamic_viscosity, pure.dynamic_viscosity, 1.0e-4);
  EXPECT_RELATIVE(
    mixed.frozen_thermal_conductivity,
    pure.frozen_thermal_conductivity,
    2.0e-4);
}

/// RP-1311 Eq. 5.6:
/// psi / phi - 1 = 2.41 (M_i - M_j)(M_i - 0.142 M_j) / (M_i + M_j)^2, for steam
/// in hydrogen 1.704, for hydrogen in steam 0.052. A trace of b changes the
/// conductivity of a by (lambda_b / lambda_a) / psi_ba - psi_ab, as that of
/// viscosity changes with phi, whose reverse is phi_ba = phi_ab mu_b M_a /
/// (mu_a M_b).
TEST(GasTransportTests, HeatMovesDifferentlyThanMomentum)
{
  const double m_a {18.01528};
  const double m_b {2.01588};
  const double sum {m_a + m_b};
  const double heavy {
    1.0 + 2.41 * (m_a - m_b) * (m_a - 0.142 * m_b) / (sum * sum)};
  const double light {
    1.0 + 2.41 * (m_b - m_a) * (m_b - 0.142 * m_a) / (sum * sum)};
  EXPECT_NEAR(heavy, 2.704, 5.0e-4);
  EXPECT_NEAR(light, 1.052, 5.0e-4);
  const double trace {1.0e-6};
  const double temperature {2000.0};
  const auto mixture = [&](const double steam)
  {
    double x[Thermochemistry::SPECIES_COUNT] {};
    x[Thermochemistry::index(Species::Water)] = steam;
    x[Thermochemistry::index(Species::Hydrogen)] = 1.0 - steam;
    return gas_transport_properties(temperature, x);
  };
  const auto steam = mixture(1.0);
  const auto hydrogen = mixture(0.0);
  const double viscosities {
    steam.dynamic_viscosity / hydrogen.dynamic_viscosity};
  const double phi_ab {
    std::pow(1.0 + std::sqrt(viscosities) * std::pow(m_b / m_a, 0.25), 2) /
    std::sqrt(8.0 * (1.0 + m_a / m_b))};
  const double phi_ba {phi_ab * m_a / m_b / viscosities};
  const double conductivities {
    hydrogen.frozen_thermal_conductivity / steam.frozen_thermal_conductivity};
  EXPECT_NEAR(
    (mixture(1.0 - trace).frozen_thermal_conductivity /
      steam.frozen_thermal_conductivity - 1.0) / trace,
    conductivities / (phi_ba * light) - phi_ab * heavy,
    1.0e-3);
}

TEST(GasTransportTests, RefusesWhatItDoesNotKnow)
{
  double x[Thermochemistry::SPECIES_COUNT] {};
  EXPECT_EQ(
    refused([&] { gas_transport_properties(2000.0, x); }),
    "sum of the mole fractions");
  x[Thermochemistry::index(Species::Water)] = 0.98;
  for (const double temperature : {499.0, 5001.0, nan_value})
  {
    EXPECT_EQ(
      refused([&] { gas_transport_properties(temperature, x); }),
      "gas temperature");
  }
  x[Thermochemistry::index(Species::Ozone)] = 0.02;
  EXPECT_THROW(gas_transport_properties(2000.0, x), Error::UncoveredSpecies);
  x[Thermochemistry::index(Species::Ozone)] = 0.005;
  EXPECT_RELATIVE(
    gas_transport_properties(2000.0, x).covered_mole_fraction,
    0.98 / 0.985,
    1.0e-15);
  x[Thermochemistry::index(Species::Hydrogen)] = -0.1;
  EXPECT_EQ(
    refused([&] { gas_transport_properties(2000.0, x); }), "mole fraction");
}

/// A law of nature does not know the units. In other units of length, mass,
/// time and temperature the coefficient is another number of the same size. The
/// form of the books, with its constant for inches and pounds, would fail.
TEST(BartzTests, HoldsInAnyUnits)
{
  const double length {1.0 / 0.3048};
  const double mass {1.0 / 14.5939};
  const double time {1.0 / 3600.0};
  const double temperature {1.8};
  const NozzleGas<double> gas {burnt_gas()};
  const NozzleGas<double> converted {
    gas.stagnation_temperature * temperature,
    gas.stagnation_pressure * mass / (length * time * time),
    gas.characteristic_velocity * length / time,
    gas.heat_capacity_ratio,
    gas.dynamic_viscosity * mass / (length * time),
    gas.frozen_heat_capacity * length * length / (time * time * temperature),
    gas.prandtl_number,
    gas.viscosity_exponent};
  const BartzCorrelation<double> there {
    converted, 0.05 * length, 0.047 * length, 1.0};
  for (const double wall : {400.0, 900.0, 3600.0})
  {
    EXPECT_RELATIVE(
      there.coefficient(1.7, 2.1, wall * temperature),
      bartz().coefficient(1.7, 2.1, wall) * mass /
        (time * time * time * temperature),
      1.0e-13);
  }
}

/// (4.2) with the densities and viscosities written out.
TEST(BartzTests, CorrectionIsThatOfTheMeanTemperature)
{
  const NozzleGas<double> gas {burnt_gas()};
  for (const double mach : {0.2, 1.0, 3.0})
  {
    for (const double wall : {500.0, 1100.0, 3000.0})
    {
      const double free_stream {gas.stagnation_temperature /
        (1.0 + (gas.heat_capacity_ratio - 1.0) / 2.0 * mach * mach)};
      const double mean {(free_stream + wall) / 2.0};
      // At one pressure the density goes with 1 / T.
      const double density_ratio {free_stream / mean};
      const double viscosity_ratio {std::pow(
        mean / gas.stagnation_temperature,
        gas.viscosity_exponent)};
      EXPECT_RELATIVE(
        bartz().property_correction(mach, wall),
        std::pow(density_ratio, 0.8) * std::pow(viscosity_ratio, 0.2),
        1.0e-14);
    }
  }
}

/// At the throat, with a wall and a gas of one temperature, a radius of
/// curvature of one diameter and slow flow, nothing is left but a pipe:
/// Nu = 0.026 Re^0.8 Pr^0.4 with the mass flux p_c / c*.
TEST(BartzTests, IsAPipeWhenNothingIsSpecial)
{
  const NozzleGas<double> gas {burnt_gas()};
  const double diameter {0.1};
  const BartzCorrelation<double> correlation {gas, 0.05, diameter, 1.0};
  const double conductivity {gas.dynamic_viscosity * gas.frozen_heat_capacity /
    gas.prandtl_number};
  const double reynolds_number {gas.stagnation_pressure /
    gas.characteristic_velocity * diameter / gas.dynamic_viscosity};
  EXPECT_RELATIVE(
    correlation.coefficient(0.0, 1.0, gas.stagnation_temperature),
    0.026 * std::pow(reynolds_number, 0.8) *
      std::pow(gas.prandtl_number, 0.4) * conductivity / diameter,
    1.0e-13);
  const BartzCorrelation<double> calibrated {gas, 0.05, diameter, 0.8};
  EXPECT_RELATIVE(
    calibrated.coefficient(1.0, 1.0, 900.0),
    0.8 * correlation.coefficient(1.0, 1.0, 900.0),
    1.0e-14);
}

/// A chamber of steam and carbon monoxide: the reference state is the gas at
/// rest with its composition frozen, and the power law of the viscosity goes
/// through the mixture rule at T_0 and 0.6 T_0.
TEST(BartzTests, TakesItsReferenceStateFromTheChamber)
{
  using Thermochemistry::GasState;
  using Thermochemistry::SolutionStatus;
  GasState<double> chamber {
    GasState<double>::failed(SolutionStatus::NotConverged, 0)};
  chamber.status = SolutionStatus::Converged;
  chamber.temperature = 3500.0;
  chamber.pressure = 2.0e7;
  chamber.frozen_heat_capacity = 2300.0;
  chamber.heat_capacity = 6000.0;
  for (double& x : chamber.composition.mole_fractions)
  {
    x = 0.0;
  }
  auto& x = chamber.composition.mole_fractions;
  x[Thermochemistry::index(Species::Water)] = 0.6;
  x[Thermochemistry::index(Species::CarbonMonoxide)] = 0.4;
  const auto gas =
    NozzleGas<double>::from_chamber_state(chamber, 1850.0, 1.14);
  const auto hot = gas_transport_properties(3500.0, x);
  const auto cold = gas_transport_properties(2100.0, x);
  EXPECT_EQ(gas.stagnation_temperature, 3500.0);
  EXPECT_EQ(gas.stagnation_pressure, 2.0e7);
  EXPECT_EQ(gas.characteristic_velocity, 1850.0);
  EXPECT_EQ(gas.heat_capacity_ratio, 1.14);
  EXPECT_EQ(gas.frozen_heat_capacity, 2300.0);
  EXPECT_RELATIVE(
    gas.dynamic_viscosity * 2300.0 / gas.prandtl_number,
    hot.frozen_thermal_conductivity,
    1.0e-14);
  EXPECT_RELATIVE(
    gas.dynamic_viscosity * std::pow(0.6, gas.viscosity_exponent),
    cold.dynamic_viscosity,
    1.0e-14);
}

TEST(BartzTests, RefusesAGasThatCannotBe)
{
  const auto with = [](auto change)
  {
    NozzleGas<double> gas {burnt_gas()};
    change(gas);
    return refused([&] { BartzCorrelation<double> {gas, 0.05, 0.047, 1.0}; });
  };
  EXPECT_EQ(
    with([](auto& gas) { gas.prandtl_number = 0.0; }), "Prandtl number");
  EXPECT_EQ(
    with([](auto& gas) { gas.heat_capacity_ratio = 1.0; }),
    "heat capacity ratio - 1");
  EXPECT_EQ(
    with([](auto& gas) { gas.viscosity_exponent = 4.0; }),
    "4 - viscosity exponent");
  EXPECT_EQ(
    with([](auto& gas) { gas.stagnation_pressure = nan_value; }),
    "stagnation pressure");
  EXPECT_EQ(
    refused([] { BartzCorrelation<double> {burnt_gas(), 0.05, 0.0, 1.0}; }),
    "throat curvature radius");
  EXPECT_THROW(
    NozzleGas<double>::from_chamber_state(
      Thermochemistry::GasState<double>::failed(
        Thermochemistry::SolutionStatus::NotConverged, 7),
      1800.0,
      1.15),
    Error::GasStateNotConverged);
}

/// Stefan's constant is what Planck's law integrates to, with the exact values
/// of the SI for k, h and c.
TEST(GasRadiationTests, BlackBodyFollowsFromPlanck)
{
  const double k {1.380649e-23};
  const double h {6.62607015e-34};
  const double c {299792458.0};
  const double sigma {2.0 * std::pow(pi, 5) * std::pow(k, 4) /
    (15.0 * std::pow(h, 3) * c * c)};
  EXPECT_RELATIVE(black_body_heat_flux(1.0), sigma, 1.0e-9);
  EXPECT_RELATIVE(
    black_body_heat_flux(3000.0), 81.0e12 * sigma, 1.0e-9);
}

/// Each gas goes with its own power law, alone and together, until the black
/// body stops them.
TEST(GasRadiationTests, GrowsWithDepthToTheBlackBody)
{
  const auto flux = [](const double steam, const double carbon_dioxide)
  {
    return gas_radiative_heat_flux(2500.0, steam, carbon_dioxide, 0.1);
  };
  EXPECT_RELATIVE(flux(4.0e5, 1.0e5), flux(4.0e5, 0.0) + flux(0.0, 1.0e5),
    1.0e-14);
  EXPECT_RELATIVE(flux(8.0e5, 0.0) / flux(4.0e5, 0.0), std::exp2(0.3), 1.0e-14);
  EXPECT_RELATIVE(flux(3.0e5, 0.0) / flux(0.0, 3.0e5), 5.74 / 4.0, 1.0e-14);
  EXPECT_EQ(flux(1.0e12, 0.0), black_body_heat_flux(2500.0));
}

//------------------------------------------------------------------------------
// Wall
//------------------------------------------------------------------------------

/// Fourier's law q = k(T) dT/dz as a differential equation, integrated from the
/// cold face through the wall, has to end at the temperature of the transform.
TEST(WallConductionTests, FollowsFouriersLawThroughTheWall)
{
  const WallConductivity<double> wall {grcop_84()};
  for (const double cold : {95.0, 293.0, 600.0})
  {
    for (const double heat_flux : {2.0e7, 9.0e7})
    {
      const double thickness {1.0e-3};
      const auto slope = [&](const double, const std::array<double, 1>& y)
      {
        return std::array<double, 1> {heat_flux / wall.at(y[0])};
      };
      const double hot {integrate<1>(slope, {cold}, thickness, 4000)[0]};
      EXPECT_RELATIVE(
        wall.hot_side_temperature(cold, heat_flux * thickness), hot, 1.0e-9);
      EXPECT_RELATIVE(
        wall.conducted(cold, hot), heat_flux * thickness, 1.0e-8);
    }
  }
}

/// (6.3) with its own derivative: the fit has its turning points where
/// -3466 + 1199 L - 102.54 L^2 is zero, at ln T = 5.23 and 6.46, so GRCop-84
/// conducts worst near 187 K and best near 641 K.
TEST(WallConductionTests, GrcopConductsBestWhereItsFitTurns)
{
  const WallConductivity<double> wall {grcop_84()};
  const double root {std::sqrt(1199.0 * 1199.0 - 4.0 * 102.54 * 3466.0)};
  for (const double sign : {-1.0, 1.0})
  {
    const double turning {std::exp((1199.0 + sign * root) / (2.0 * 102.54))};
    const double there {wall.at(turning)};
    for (const double away : {-60.0, 60.0})
    {
      if (sign < 0.0)
      {
        EXPECT_GT(wall.at(turning + away), there);
      }
      else
      {
        EXPECT_LT(wall.at(turning + away), there);
      }
    }
  }
  const auto range = wall.temperature_range();
  EXPECT_EQ(range[0], 90.0);
  EXPECT_EQ(range[1], 1173.0);
  EXPECT_THROW(
    wall.check_temperature(1174.0), Error::WallTemperatureOutsideData);
  EXPECT_THROW(
    wall.check_temperature(nan_value), Error::WallTemperatureOutsideData);
}

TEST(WallConductionTests, RefusesPointsThatAreNotATable)
{
  using Points = std::vector<std::array<double, 2>>;
  const auto with = [](const Points& points)
  {
    return refused([&] { WallConductivity<double> {points}; });
  };
  EXPECT_EQ(with({{300.0, 300.0}}), "number of conductivity points");
  EXPECT_EQ(
    with({{300.0, 300.0}, {300.0, 310.0}}), "step of the wall temperature");
  EXPECT_EQ(with({{300.0, 300.0}, {400.0, 0.0}}), "wall conductivity");
}

/// The conductance Y(z) of the part of a rib beyond z, heat over excess
/// temperature, obeys Riccati's equation dY/dz = 2 h - Y^2 / (k delta) with
/// Y = 0 at the insulated tip. At the root it is 2 h H eta.
TEST(FinTests, ConductanceObeysRiccatisEquation)
{
  const double conductivity {320.0};
  const double thickness {0.9e-3};
  for (const double coefficient : {1.0e3, 6.0e4, 5.0e5})
  {
    for (const double depth : {0.3e-3, 3.0e-3, 9.0e-3})
    {
      const auto slope = [&](const double, const std::array<double, 1>& y)
      {
        return std::array<double, 1> {
          2.0 * coefficient - y[0] * y[0] / (conductivity * thickness)};
      };
      const double conductance {integrate<1>(slope, {0.0}, depth, 2000)[0]};
      EXPECT_RELATIVE(
        fin_efficiency(coefficient, conductivity, thickness, depth),
        conductance / (2.0 * coefficient * depth),
        1.0e-9);
    }
  }
  EXPECT_EQ(fin_efficiency(1.0e5, 300.0, 1.0e-3, 0.0), 1.0);
}

/// The answer first: wall temperatures of 800 and 450 K in a metal with
/// k = 420 - 0.2 T, whose integral is known. The coefficients that belong to
/// them have to give them back.
TEST(WallBalanceTests, ReturnsTheTemperaturesItWasMadeFor)
{
  const WallConductivity<double> wall {{{100.0, 400.0}, {1100.0, 200.0}}};
  const double thickness {1.0e-3};
  const double hot {800.0};
  const double cold {450.0};
  const double bulk {130.0};
  const double adiabatic {3400.0};
  const double radiation {4.0e5};
  const double heat_flux {
    (420.0 * (hot - cold) - 0.1 * (hot * hot - cold * cold)) / thickness};
  const double gas_coefficient {(heat_flux - radiation) / (adiabatic - hot)};
  // One that itself falls with the wall temperature.
  const double coolant_constant {
    heat_flux / (cold - bulk) * std::pow(cold / bulk, 0.57)};
  const WallBalance<double> balance {solve_wall_balance(
    [&](const double surface)
    {
      return gas_coefficient * (adiabatic - surface) + radiation;
    },
    adiabatic,
    wall,
    thickness,
    [&](const double floor)
    {
      return coolant_constant * std::pow(bulk / floor, 0.57) * (floor - bulk);
    },
    bulk)};
  EXPECT_RELATIVE(balance.heat_flux, heat_flux, 1.0e-12);
  EXPECT_RELATIVE(balance.gas_side_temperature, hot, 1.0e-13);
  EXPECT_RELATIVE(balance.coolant_side_temperature, cold, 1.0e-13);
}

/// The heat flux of the gas falls with the wall temperature also above the
/// adiabatic one, for every exponent that is admitted: note, section 9. Without
/// that a balance would not be the only one.
TEST(WallBalanceTests, GasSideFallsWithTheWallTemperature)
{
  const WallProfile<double> throat {{{0.0, 0.05}, {0.1, 0.12}}};
  for (const double exponent : {0.0, 0.66, 3.9})
  {
    NozzleGas<double> gas {burnt_gas()};
    gas.viscosity_exponent = exponent;
    const BartzGasSide<double> side {
      throat, BartzCorrelation<double> {gas, 0.05, 0.047, 1.0}};
    for (const std::size_t station : {0, 1})
    {
      double last {std::numeric_limits<double>::infinity()};
      for (double wall {50.0}; wall < 2.0e4; wall *= 1.1)
      {
        const double here {side.heat_flux(station, wall)};
        EXPECT_LT(here, last);
        last = here;
      }
    }
  }
}

/// A coolant that boils at 350 K takes suddenly more. For a gas in between
/// there is no balance, and saying so beats a wall temperature that is wrong.
TEST(WallBalanceTests, NamesAJump)
{
  const auto solve = [](const double gas_flux)
  {
    return solve_wall_balance(
      [=](const double) { return gas_flux; },
      1000.0,
      metal(300.0),
      1.0e-4,
      [](const double floor)
      {
        return (floor < 350.0 ? 1.0e5 : 3.0e5) * (floor - 300.0);
      },
      300.0);
  };
  EXPECT_RELATIVE(solve(4.9e6).coolant_side_temperature, 349.0, 1.0e-13);
  EXPECT_RELATIVE(solve(1.8e7).coolant_side_temperature, 360.0, 1.0e-13);
  try
  {
    solve(1.0e7);
    FAIL();
  }
  catch (const Error::HeatFluxJumps& error)
  {
    EXPECT_RELATIVE(error.wall_temperature, 350.0, 1.0e-12);
  }
}

TEST(WallBalanceTests, NamesWhatIsWrong)
{
  const auto coolant = [](const double floor)
  {
    return 1.0e5 * (floor - 300.0);
  };
  const auto solve = [&](
    const double adiabatic,
    const double thickness,
    const WallConductivity<double>& wall)
  {
    return solve_wall_balance(
      [=](const double surface) { return 1.0e4 * (adiabatic - surface); },
      adiabatic,
      wall,
      thickness,
      coolant,
      300.0);
  };
  EXPECT_THROW(solve(290.0, 1.0e-3, metal(300.0)), Error::WallNotHeated);
  EXPECT_THROW(solve(300.0, 1.0e-3, metal(300.0)), Error::WallNotHeated);
  EXPECT_EQ(
    refused([&] { solve(3000.0, -1.0e-3, metal(300.0)); }), "liner thickness");
  EXPECT_THROW(
    solve(3500.0, 2.0e-2, grcop_84()), Error::WallTemperatureOutsideData);
  // The gas side at 687 K is inside these data, the other at 590 K is not.
  EXPECT_THROW(
    solve(3500.0, 1.0e-3, WallConductivity<double> {
      {{650.0, 300.0}, {4000.0, 300.0}}}),
    Error::WallTemperatureOutsideData);
}

/// The answer first, again: what a wall of 1400 K radiates to 300 K, as the
/// heat flux of a gas of 2800 K.
TEST(RadiationCoolingTests, ReturnsTheTemperatureItWasMadeFor)
{
  const RadiatingWall<double> wall {0.8, 0.9, 300.0};
  const double radiated {0.72 * STEFAN_BOLTZMANN_CONSTANT *
    (std::pow(1400.0, 4) - std::pow(300.0, 4))};
  EXPECT_RELATIVE(wall.radiated_heat_flux(1400.0), radiated, 1.0e-14);
  const double coefficient {radiated / 1400.0};
  EXPECT_RELATIVE(
    radiation_equilibrium_temperature(
      [=](const double surface) { return coefficient * (2800.0 - surface); },
      2800.0,
      wall),
    1400.0,
    1.0e-13);
  // Surroundings hotter than half of the adiabatic wall.
  const RadiatingWall<double> oven {1.0, 1.0, 1000.0};
  const double found {radiation_equilibrium_temperature(
    [](const double surface) { return 300.0 * (1200.0 - surface); },
    1200.0,
    oven)};
  EXPECT_RELATIVE(
    oven.radiated_heat_flux(found), 300.0 * (1200.0 - found), 1.0e-10);
  EXPECT_THROW(
    radiation_equilibrium_temperature(
      [](const double surface) { return 300.0 * (900.0 - surface); },
      900.0,
      oven),
    Error::WallNotHeated);
  EXPECT_EQ(
    refused([] { RadiatingWall<double> {1.1, 1.0, 0.0}; }), "emissivity");
  EXPECT_EQ(
    refused([] { RadiatingWall<double> {0.9, 0.0, 0.0}; }), "view factor");
}

//------------------------------------------------------------------------------
// Coolant
//------------------------------------------------------------------------------

/// The three regimes of a pipe: Poiseuille; Blasius, 0.3164 Re^(-1/4), for a
/// smooth one below 10^5; von Karman and Nikuradse,
/// f = [2 log10(3.7 D / e)]^(-2), for a rough one at any large Reynolds number.
TEST(ChannelFlowTests, FrictionInItsThreeRegimes)
{
  EXPECT_RELATIVE(
    churchill_friction_factor(200.0, 0.001), 64.0 / 200.0, 1.0e-9);
  // Between laminar and turbulent flow; (8.3) worked out in 30 digits.
  EXPECT_RELATIVE(
    churchill_friction_factor(2300.0, 0.0), 0.0308400984004100, 1.0e-13);
  for (const double reynolds_number : {1.0e4, 3.0e4, 1.0e5})
  {
    EXPECT_RELATIVE(
      churchill_friction_factor(reynolds_number, 0.0),
      0.3164 * std::pow(reynolds_number, -0.25),
      0.03);
  }
  for (const double relative_roughness : {1.0e-4, 1.0e-3, 0.02})
  {
    EXPECT_RELATIVE(
      churchill_friction_factor(1.0e12, relative_roughness),
      std::pow(2.0 * std::log10(3.7 / relative_roughness), -2.0),
      0.005);
  }
}

/// (8.1) as a ratio of two Stanton numbers, St = (f / 8) / (1 + c (Pr xi - 1)):
/// resistance of the sublayer next to that of the core. For Pr = 1 at a very
/// large Reynolds number the sublayer does not count, and heat goes like
/// momentum.
TEST(ChannelFlowTests, RoughnessWorksOnTheCoreOnly)
{
  EXPECT_RELATIVE(roughness_factor(3.0, 1.0e60, 1.0), 3.0, 1.0e-6);
  for (const double prandtl_number : {0.7, 2.0, 8.0})
  {
    const double reynolds_number {4.0e5};
    const double c {1.5 * std::pow(prandtl_number, -1.0 / 6.0) *
      std::pow(reynolds_number, -0.125)};
    const auto stanton = [&](const double ratio)
    {
      return ratio / (1.0 + c * (prandtl_number * ratio - 1.0));
    };
    EXPECT_RELATIVE(
      roughness_factor(2.2, reynolds_number, prandtl_number),
      stanton(2.2) / stanton(1.0),
      1.0e-14);
  }
  // One power of ten in the ratio of the diameters is 10^0.1.
  EXPECT_RELATIVE(
    curvature_factor(1.0e6, 1.0e-3, 0.05) /
      curvature_factor(1.0e6, 1.0e-3, 0.5),
    std::pow(10.0, 0.1),
    1.0e-14);
  EXPECT_EQ(curvature_factor(1.0e6, 1.0e-3, 1.0e3), 1.0);
  EXPECT_EQ(curvature_factor(1.0e9, 1.0e-3, 1.0e-3), 1.4);
}

/// For a perfect gas the mean heat capacity is the heat capacity and the
/// density goes with 1 / T, so Bishop's form is a power of the temperature
/// ratio as Taylor's is.
TEST(ChannelFlowTests, FormsForAPerfectGas)
{
  const PerfectGas<double> gas {};
  const ChannelFlow<double> flow {
    gas, gas.state(300.0, 1.0e7), 1.0e4, 2.0e-3, 0.0};
  const double prandtl_number {1.0e-5 * 1750.0 / 0.025};
  EXPECT_RELATIVE(flow.reynolds_number, 2.0e6, 1.0e-14);
  EXPECT_RELATIVE(flow.prandtl_number, prandtl_number, 1.0e-14);
  EXPECT_EQ(flow.roughness_factor, 1.0);
  const double scale {0.025 / 2.0e-3};
  const double pipe {
    0.023 * std::pow(2.0e6, 0.8) * std::pow(prandtl_number, 0.4) * scale};
  const double bishop {
    0.0069 * std::pow(2.0e6, 0.9) * std::pow(prandtl_number, 0.66) * scale};
  using Correlation = CoolantCorrelation<double>;
  for (const double wall : {300.0, 450.0, 900.0})
  {
    const auto found = [&](const Correlation& correlation)
    {
      return flow.coefficient(gas, correlation, wall);
    };
    EXPECT_RELATIVE(found(Correlation::dittus_boelter()), pipe, 1.0e-13);
    EXPECT_RELATIVE(
      found(Correlation::taylor()),
      pipe * std::pow(300.0 / wall, 0.57),
      1.0e-13);
    EXPECT_RELATIVE(
      found(Correlation::bishop()),
      bishop * std::pow(300.0 / wall, 0.43),
      1.0e-13);
    EXPECT_EQ(found(Correlation::prescribed(5.0)), 5.0);
  }
  // Beyond the data the last temperature counts.
  EXPECT_RELATIVE(
    flow.coefficient(gas, Correlation::bishop(), 9000.0),
    bishop * std::pow(300.0 / 5000.0, 0.43),
    1.0e-13);
  EXPECT_EQ(
    refused([] { Correlation::prescribed(-1.0); }), "coolant-side coefficient");
}

/// Methane of 30 bar boils at one temperature. The flag turns there, for the
/// liquid only.
TEST(ChannelFlowTests, FlagTurnsAtTheBoilingPoint)
{
  const auto methane = Propellants::methane<double>();
  const double boiling {
    methane.saturation_at_pressure(3.0e6).temperature};
  const FluidState<double> liquid {methane.state(130.0, 3.0e6)};
  EXPECT_FALSE(wall_may_boil(methane, liquid, boiling - 0.01));
  EXPECT_TRUE(wall_may_boil(methane, liquid, boiling + 0.01));
  EXPECT_TRUE(wall_may_boil(methane, liquid, 900.0));
  EXPECT_FALSE(wall_may_boil(methane, methane.state(130.0, 6.0e6), 900.0));
  EXPECT_FALSE(wall_may_boil(methane, methane.state(250.0, 3.0e6), 900.0));
}

//------------------------------------------------------------------------------
// The march, with a perfect gas
//------------------------------------------------------------------------------

/// f L* / D of Fanno's line, from a Mach number to one.
double fanno(const double mach, const double gamma)
{
  const double square {mach * mach};
  return (1.0 - square) / (gamma * square) +
    (gamma + 1.0) / (2.0 * gamma) *
      std::log((gamma + 1.0) * square / (2.0 + (gamma - 1.0) * square));
}

/// A gas with hardly any heat in a pipe of one section: friction alone moves it
/// along Fanno's line toward Mach one. The pressure drop has acceleration in it
/// here, a third of the whole.
TEST(CoolingJacketTests, FrictionFollowsFannosLine)
{
  const PerfectGas<double> gas {};
  const double sound {std::sqrt(1.4 * 500.0 * 300.0)};
  const double mass_flow {
    0.4 * sound * 1.0e7 / (500.0 * 300.0) * 100.0 * 4.0e-6};
  const CoolantSupply<double> supply {mass_flow, 300.0, 1.0e7};
  std::vector<double> errors {};
  double friction_factor {};
  for (const std::size_t panels : {20, 40})
  {
    const Tube tube {
      0.12, panels, 1.0e-6, CoolantCorrelation<double>::dittus_boelter()};
    const auto solution =
      tube.jacket.solve(tube.gas, gas, supply, FlowDirection::CoFlow);
    friction_factor = solution.outlet().coolant.friction_factor;
    EXPECT_RELATIVE(solution.inlet().coolant_mach_number(), 0.4, 1.0e-12);
    EXPECT_RELATIVE(
      solution.outlet().total_enthalpy,
      solution.inlet().total_enthalpy,
      1.0e-9);
    const double passed {fanno(0.4, 1.4) -
      fanno(solution.outlet().coolant_mach_number(), 1.4)};
    errors.push_back(passed / (friction_factor * 0.12 / 2.0e-3) - 1.0);
  }
  EXPECT_LT(std::abs(errors[1]), 3.0e-4);
  EXPECT_NEAR(errors[0] / errors[1], 4.0, 0.15);

  // Longer than L* the pipe chokes, and the march says where.
  const double longest {fanno(0.4, 1.4) * 2.0e-3 / friction_factor};
  const Tube too_long {
    1.5 * longest, 600, 1.0e-6, CoolantCorrelation<double>::dittus_boelter()};
  try
  {
    too_long.jacket.solve(too_long.gas, gas, supply, FlowDirection::CoFlow);
    FAIL();
  }
  catch (const JacketError& error)
  {
    EXPECT_THROW(error.rethrow_nested(), Error::CoolantChoked);
    EXPECT_NEAR(static_cast<double>(error.station()) / 600.0, 1.0 / 1.5, 0.01);
  }
}

/// Channels that narrow to 0.7 of their section within a nanometer: no
/// friction, no heat, an isentropic nozzle. (10.2) has to turn pressure into
/// velocity in second order of the change of the section.
TEST(CoolingJacketTests, NarrowChannelIsAnIsentropicNozzle)
{
  const PerfectGas<double> gas {};
  const double first_mach {0.35};
  const double sound {std::sqrt(1.4 * 500.0 * 300.0)};
  const double mass_flow {
    first_mach * sound * 1.0e7 / (500.0 * 300.0) * 100.0 * 4.0e-6};
  const double last_mach {subsonic_mach_at_area_ratio(
    0.7 * area_ratio_at_mach(first_mach, 1.4), 1.4)};
  const double expected {1.0e7 *
    static_to_stagnation_pressure_ratio(last_mach, 1.4) /
    static_to_stagnation_pressure_ratio(first_mach, 1.4)};
  std::vector<double> errors {};
  for (const std::size_t panels : {16, 32})
  {
    const WallProfile<double> profile {Tube::points(1.0e-9, panels)};
    std::vector<ChannelSection<double>> sections {};
    for (std::size_t i {0}; i <= panels; ++i)
    {
      const double share {
        static_cast<double>(i) / static_cast<double>(panels)};
      sections.push_back({2.0e-3 * (1.0 - 0.3 * share), 2.0e-3, 1.0e-3, 1.0});
    }
    const CoolingJacket<double> jacket {
      profile, sections, 100, 0.0, metal(300.0),
      CoolantCorrelation<double>::dittus_boelter()};
    const PrescribedGasSide<double> side {
      std::vector<PrescribedGasStation<double>>(
        panels + 1, {1.0e-6, 3000.0, 0.0, 5.0e6})};
    const auto solution = jacket.solve(
      side, gas, {mass_flow, 300.0, 1.0e7}, FlowDirection::CoFlow);
    EXPECT_NEAR(solution.outlet().coolant_mach_number(), last_mach, 2.0e-3);
    errors.push_back(solution.outlet().coolant.bulk.pressure / expected - 1.0);
  }
  EXPECT_LT(std::abs(errors[1]), 2.0e-4);
  EXPECT_NEAR(errors[0] / errors[1], 4.0, 0.1);
}

/// Heat and friction together. With constant coefficients the square of the
/// Mach number m and the total temperature T_0 of a perfect gas obey
///
///   T_0' = P U (T_aw - T) / (mdot c_p)
///   m' / m = theta / (1 - m) [ (1 + gamma m) T_0' / T_0 + gamma m f / D ]
///
/// with theta = 1 + (gamma - 1) m / 2 and T = T_0 / theta, which follows from
/// mass, momentum and energy without the enthalpy and pressure of the march.
TEST(CoolingJacketTests, HeatAndFrictionMoveTheMachNumber)
{
  const PerfectGas<double> gas {};
  const double gamma {1.4};
  const double length {0.08};
  const double mass_flow {4.0};
  const double gas_coefficient {1.0e4};
  const double coolant_coefficient {3.0e4};
  const double rib {2.0 * pi * 0.061 / 100.0 - 2.0e-3};
  const double number {
    2.0e-3 * std::sqrt(2.0 * coolant_coefficient / (300.0 * rib))};
  const double wetted {2.0e-3 + 2.0 * 2.0e-3 * std::tanh(number) / number};
  const double perimeter {2.0 * pi * 0.06};
  const double conductance {1.0 / (1.0 / gas_coefficient + 1.0e-3 / 300.0 +
    perimeter / (100.0 * wetted * coolant_coefficient))};
  const double mass_flux {mass_flow / (100.0 * 4.0e-6)};
  const double friction_factor {
    churchill_friction_factor(mass_flux * 2.0e-3 / 1.0e-5, 2.5e-3)};
  const auto slope = [&](const double, const std::array<double, 2>& y)
  {
    const auto [square, total] = y;
    const double theta {1.0 + (gamma - 1.0) / 2.0 * square};
    const double total_slope {perimeter * conductance *
      (3000.0 - total / theta) / (mass_flow * gas.heat_capacity())};
    return std::array<double, 2> {
      square * theta / (1.0 - square) *
        ((1.0 + gamma * square) * total_slope / total +
          gamma * square * friction_factor / 2.0e-3),
      total_slope};
  };
  const double first_mach {
    mass_flux * 500.0 * 300.0 / 1.0e7 / std::sqrt(gamma * 500.0 * 300.0)};
  const auto exact = integrate<2>(
    slope,
    {first_mach * first_mach,
      300.0 * (1.0 + (gamma - 1.0) / 2.0 * first_mach * first_mach)},
    length,
    2000);
  const double exact_temperature {
    exact[1] / (1.0 + (gamma - 1.0) / 2.0 * exact[0])};
  // p = G (R T / gamma)^(1/2) / M.
  const double exact_pressure {mass_flux *
    std::sqrt(500.0 * exact_temperature / (gamma * exact[0]))};

  std::vector<double> temperatures {};
  std::vector<double> pressures {};
  for (const std::size_t panels : {20, 40})
  {
    const Tube tube {
      length, panels, gas_coefficient,
      CoolantCorrelation<double>::prescribed(coolant_coefficient)};
    const auto solution = tube.jacket.solve(
      tube.gas, gas, {mass_flow, 300.0, 1.0e7}, FlowDirection::Counterflow);
    temperatures.push_back(solution.outlet().coolant.bulk.temperature);
    pressures.push_back(solution.outlet().coolant.bulk.pressure);
  }
  // It is heated by more than 60 K and accelerated.
  EXPECT_GT(exact_temperature, 360.0);
  EXPECT_GT(exact[0], 1.3 * first_mach * first_mach);
  EXPECT_NEAR(
    (temperatures[0] - exact_temperature) /
      (temperatures[1] - exact_temperature),
    4.0,
    0.1);
  EXPECT_NEAR(
    (pressures[0] - exact_pressure) / (pressures[1] - exact_pressure),
    4.0,
    0.1);
  EXPECT_RELATIVE(
    (4.0 * temperatures[1] - temperatures[0]) / 3.0,
    exact_temperature,
    1.0e-7);
  EXPECT_RELATIVE(
    (4.0 * pressures[1] - pressures[0]) / 3.0, exact_pressure, 1.0e-7);
}

//------------------------------------------------------------------------------
// The march, in a chamber
//------------------------------------------------------------------------------

/// 160 channels, 1 mm wide, whose depth follows the radius.
std::vector<ChannelSection<double>> channels_along(
  const WallProfile<double>& profile)
{
  std::vector<ChannelSection<double>> sections {};
  for (const double radius : profile.radii())
  {
    sections.push_back({1.0e-3, 0.03 * radius + 1.0e-3, 1.0e-3, 1.0});
  }
  return sections;
}

struct MethaneChamber
{
  explicit MethaneChamber(const std::size_t panels):
    profile{WallProfile<double>::from_chamber(
      chamber_of(0.05), bell_of(0.05), 0.2, panels)},
    gas{profile, bartz()},
    jacket{
      profile, channels_along(profile), 160, 5.0e-6, grcop_84(),
      CoolantCorrelation<double>::taylor()}
  {}

  WallProfile<double> profile;
  BartzGasSide<double> gas;
  CoolingJacket<double> jacket;
};

constexpr CoolantSupply<double> methane_supply {9.5, 120.0, 2.5e7};

/// Methane in a chamber of 100 bar against a solution by other means: SciPy
/// 1.18.1 solve_ivp (RK45, 1e-8) along the smooth contour with CoolProp 8.1.0
/// for the equation of state. Note, section 16.
TEST(CoolingJacketTests, MethaneChamberAgreesWithAnIndependentSolution)
{
  const auto methane = Propellants::methane<double>();
  std::vector<std::array<double, 3>> found {};
  for (const std::size_t panels : {8, 16})
  {
    const MethaneChamber chamber {panels};
    const auto solution = chamber.jacket.solve(
      chamber.gas, methane, methane_supply, FlowDirection::Counterflow);
    const auto throat = std::find_if(
      solution.stations.begin(),
      solution.stations.end(),
      [](const auto& station) { return station.axial_position == 0.0; });
    ASSERT_NE(throat, solution.stations.end());
    EXPECT_FALSE(throat->wall_may_boil);
    found.push_back({
      solution.heat_load,
      solution.pressure_drop(),
      throat->gas_side_wall_temperature});
  }
  const std::array<double, 3> expected {7.11543e6, 64.924e5, 921.27};
  for (std::size_t i {0}; i < 3; ++i)
  {
    EXPECT_RELATIVE(
      (4.0 * found[1][i] - found[0][i]) / 3.0, expected[i], 1.0e-4);
  }
}

/// What a station reports fits together: the gas gives the heat flux, the wall
/// conducts it, the coolant takes it, and the enthalpy of the coolant grows by
/// the heat load.
template <typename Fluid>
void expect_a_balance(
  const JacketSolution<double>& solution,
  const CoolingJacket<double>& jacket,
  const WallConductivity<double>& wall,
  const double channel_count,
  const Fluid& coolant,
  const CoolantSupply<double>& supply)
{
  for (std::size_t i {0}; i < solution.stations.size(); ++i)
  {
    const JacketStation<double>& station {solution.stations[i]};
    const ChannelSection<double>& section {jacket.sections()[i]};
    EXPECT_RELATIVE(
      station.gas_side_coefficient *
        (station.adiabatic_wall_temperature -
          station.gas_side_wall_temperature),
      station.heat_flux,
      1.0e-10);
    EXPECT_RELATIVE(
      wall.conducted(
        station.coolant_side_wall_temperature,
        station.gas_side_wall_temperature),
      station.heat_flux * section.liner_thickness,
      1.0e-9);
    EXPECT_RELATIVE(
      station.coolant_side_coefficient * channel_count *
        (section.width + 2.0 * station.fin_efficiency * section.depth) *
        (station.coolant_side_wall_temperature -
          station.coolant.bulk.temperature),
      station.heat_per_length,
      1.0e-9);
    EXPECT_RELATIVE(
      station.total_enthalpy,
      coolant.state(
        station.coolant.bulk.temperature,
        station.coolant.bulk.pressure).specific_enthalpy +
        std::pow(station.coolant.velocity(), 2) / 2.0,
      1.0e-8);
    ASSERT_TRUE(station.wall_load().has_value());
    EXPECT_EQ(
      station.wall_load()->net_pressure(),
      station.coolant.bulk.pressure - station.gas_pressure);
  }
  EXPECT_RELATIVE(
    supply.mass_flow *
      (solution.outlet().total_enthalpy - solution.inlet().total_enthalpy),
    solution.heat_load,
    1.0e-12);
  for (const auto& station : solution.stations)
  {
    EXPECT_LE(
      station.gas_side_wall_temperature,
      solution.hottest_station().gas_side_wall_temperature);
  }
}

TEST(CoolingJacketTests, EveryStationIsABalance)
{
  const auto methane = Propellants::methane<double>();
  const MethaneChamber chamber {6};
  for (const auto& correlation : {
    CoolantCorrelation<double>::dittus_boelter(),
    CoolantCorrelation<double>::taylor(),
    CoolantCorrelation<double>::bishop()})
  {
    const CoolingJacket<double> jacket {
      chamber.profile, channels_along(chamber.profile), 160, 5.0e-6,
      metal(300.0), correlation};
    for (const FlowDirection direction : {
      FlowDirection::CoFlow, FlowDirection::Counterflow})
    {
      expect_a_balance(
        jacket.solve(chamber.gas, methane, methane_supply, direction),
        jacket,
        metal(300.0),
        160.0,
        methane,
        methane_supply);
    }
  }
}

/// Hydrogen of 40 K, which the wall data of copper do not reach, in a metal
/// that does not care. It leaves warmer than any cryogenic liquid.
TEST(CoolingJacketTests, HydrogenChamber)
{
  const auto hydrogen = Propellants::parahydrogen<double>();
  const MethaneChamber chamber {6};
  const CoolingJacket<double> jacket {
    chamber.profile, channels_along(chamber.profile), 160, 5.0e-6,
    metal(300.0), CoolantCorrelation<double>::taylor()};
  const CoolantSupply<double> supply {3.0, 40.0, 2.5e7};
  const auto solution = jacket.solve(
    chamber.gas, hydrogen, supply, FlowDirection::Counterflow);
  expect_a_balance(
    solution, jacket, metal(300.0), 160.0, hydrogen, supply);
  EXPECT_GT(solution.outlet().coolant.bulk.temperature, 150.0);
}

/// The coolant does not know which way the gas flows. A chamber turned around,
/// with the gas side turned with it, gives the same stations in reverse.
TEST(CoolingJacketTests, MirroredChamberGivesTheMirroredAnswer)
{
  const auto methane = Propellants::methane<double>();
  const MethaneChamber chamber {5};
  const std::size_t count {chamber.profile.size()};
  std::vector<WallProfile<double>::Point> points {};
  std::vector<PrescribedGasStation<double>> there {};
  std::vector<PrescribedGasStation<double>> mirrored {};
  std::vector<ChannelSection<double>> sections {
    channels_along(chamber.profile)};
  for (std::size_t i {0}; i < count; ++i)
  {
    const std::size_t j {count - 1 - i};
    points.push_back({
      -chamber.profile.axial_positions()[j], chamber.profile.radii()[j]});
    there.push_back({
      chamber.gas.coefficient(i, 900.0),
      chamber.gas.adiabatic_wall_temperature(i),
      0.0,
      chamber.gas.static_pressure(i)});
  }
  mirrored.assign(there.rbegin(), there.rend());
  std::reverse(sections.begin(), sections.end());
  const CoolingJacket<double> jacket {
    WallProfile<double> {points}, sections, 160, 5.0e-6, grcop_84(),
    CoolantCorrelation<double>::taylor()};
  const auto forward = jacket.solve(
    PrescribedGasSide<double> {mirrored}, methane, methane_supply,
    FlowDirection::CoFlow);
  const auto backward = chamber.jacket.solve(
    PrescribedGasSide<double> {there}, methane, methane_supply,
    FlowDirection::Counterflow);
  EXPECT_RELATIVE(forward.heat_load, backward.heat_load, 1.0e-12);
  EXPECT_RELATIVE(forward.pressure_drop(), backward.pressure_drop(), 1.0e-10);
  for (std::size_t i {0}; i < count; ++i)
  {
    EXPECT_RELATIVE(
      forward.stations[i].gas_side_wall_temperature,
      backward.stations[count - 1 - i].gas_side_wall_temperature,
      1.0e-11);
  }
}

/// The factor of a section is a factor on the coefficient.
TEST(CoolingJacketTests, EnhancementMultipliesTheCoefficient)
{
  const Tube tube {
    0.08, 8, 5.0e3, CoolantCorrelation<double>::prescribed(6.0e4)};
  const CoolingJacket<double> enhanced {
    tube.profile,
    std::vector<ChannelSection<double>>(9, {2.0e-3, 2.0e-3, 1.0e-3, 1.5}),
    100, 5.0e-6, metal(300.0), CoolantCorrelation<double>::prescribed(4.0e4)};
  const PerfectGas<double> gas {};
  const CoolantSupply<double> supply {4.0, 300.0, 1.0e7};
  const auto one =
    tube.jacket.solve(tube.gas, gas, supply, FlowDirection::CoFlow);
  const auto other =
    enhanced.solve(tube.gas, gas, supply, FlowDirection::CoFlow);
  EXPECT_RELATIVE(other.outlet().coolant_side_coefficient, 6.0e4, 1.0e-15);
  EXPECT_RELATIVE(other.heat_load, one.heat_load, 1.0e-13);
}

/// Single precision ends too, and is right to four digits.
TEST(CoolingJacketTests, MarchesInSinglePrecision)
{
  const auto run = []<std::floating_point Field>(const Field)
  {
    const auto f = [](const double value) { return static_cast<Field>(value); };
    std::vector<std::array<Field, 2>> points {};
    for (int i {0}; i <= 20; ++i)
    {
      points.push_back({f(-1.0 + 0.01 * i), f(0.06)});
    }
    const CoolingJacket<Field> jacket {
      WallProfile<Field> {points},
      std::vector<ChannelSection<Field>>(
        21, {f(2.0e-3), f(2.0e-3), f(1.0e-3), f(1.0)}),
      100,
      f(5.0e-6),
      WallConductivity<Field> {{{f(1.0), f(300.0)}, {f(6000.0), f(300.0)}}},
      CoolantCorrelation<Field>::bishop()};
    const PrescribedGasSide<Field> side {
      std::vector<PrescribedGasStation<Field>>(
        21, {f(4.0e3), f(3000.0), f(0.0), f(5.0e6)})};
    return static_cast<double>(jacket.solve(
      side,
      PerfectGas<Field> {},
      {f(3.0), f(300.0), f(1.0e7)},
      FlowDirection::CoFlow).outlet().gas_side_wall_temperature);
  };
  EXPECT_RELATIVE(run(1.0f), run(1.0), 1.0e-4);
}

template <typename Cause, typename Call>
void expect_jacket_error(Call&& call, const std::size_t station)
{
  try
  {
    call();
    FAIL() << "no error";
  }
  catch (const JacketError& error)
  {
    EXPECT_EQ(error.station(), station) << error.what();
    EXPECT_THROW(error.rethrow_nested(), Cause) << error.what();
  }
}

TEST(CoolingJacketTests, SaysWhereAndWhyItStops)
{
  const auto methane = Propellants::methane<double>();
  const Tube tube {0.4, 10, 5.0e3, CoolantCorrelation<double>::taylor()};
  const auto solve = [&](
    const double mass_flow,
    const double temperature,
    const double pressure,
    const FlowDirection direction)
  {
    return tube.jacket.solve(
      tube.gas, methane, {mass_flow, temperature, pressure}, direction);
  };
  using enum FlowDirection;
  EXPECT_NO_THROW(solve(6.0, 130.0, 2.0e7, CoFlow));
  expect_jacket_error<PropellantError<double>::Solid>(
    [&] { solve(6.0, 95.0, 8.0e7, Counterflow); }, 10);
  expect_jacket_error<Error::CoolantNotTurbulent>(
    [&] { solve(0.02, 130.0, 2.0e7, CoFlow); }, 0);
  expect_jacket_error<PropellantError<double>::TemperatureOutOfRange>(
    [&] { solve(6.0, nan_value, 2.0e7, CoFlow); }, 0);
  EXPECT_EQ(
    refused([&] { solve(0.0, 130.0, 2.0e7, CoFlow); }), "coolant mass flow");
  EXPECT_THROW(
    tube.jacket.solve(
      PrescribedGasSide<double> {{{5.0e3, 3000.0, 0.0, 5.0e6}}},
      methane,
      {6.0, 130.0, 2.0e7},
      CoFlow),
    Error::StationCountMismatch);
  // Bishop's form asks for the coolant at the wall. A gas whose data end at
  // 400 K cannot say what it is like at a wall that is hotter.
  const Tube hot {0.4, 10, 5.0e3, CoolantCorrelation<double>::bishop()};
  PerfectGas<double> short_table {};
  short_table.highest_temperature = 400.0;
  expect_jacket_error<PropellantError<double>::TemperatureOutOfRange>(
    [&]
    {
      hot.jacket.solve(hot.gas, short_table, {4.0, 300.0, 1.0e7}, CoFlow);
    },
    0);
  // Channels as wide as the circumference leave no rib.
  EXPECT_EQ(
    refused([&]
    {
      CoolingJacket<double> {
        tube.profile,
        std::vector<ChannelSection<double>>(
          11, {2.0 * pi * 0.061 / 100.0, 2.0e-3, 1.0e-3, 1.0}),
        100, 0.0, metal(300.0), CoolantCorrelation<double>::taylor()};
    }),
    "rib thickness");
}

//------------------------------------------------------------------------------
// Contour, gas flow and film
//------------------------------------------------------------------------------

/// The corners of the contour are stations, and between them the wall is that
/// of the nozzle and the cone. Area of the cooled wall against the closed forms
/// of its parts as far as the parabola.
TEST(WallProfileTests, JoinsChamberAndNozzle)
{
  const ChamberGeometry<double> chamber {chamber_of(0.05)};
  const Nozzle::BellContour<double> nozzle {bell_of(0.05)};
  const auto& up = nozzle.upstream_arc();
  const auto& down = nozzle.downstream_arc();
  const double end {down.axial_extent() * (1.0 + 1.0e-9)};
  const double cone_rise {chamber.chamber_radius() - up.end_radius()};
  const double exact {
    2.0 * pi * chamber.chamber_radius() * chamber.cylinder_length() +
    pi * (chamber.chamber_radius() + up.end_radius()) * cone_rise /
      std::sin(30.0 * degree) +
    up.surface_area() + down.surface_area()};
  std::vector<double> errors {};
  for (const std::size_t panels : {10, 20})
  {
    const auto profile =
      WallProfile<double>::from_chamber(chamber, nozzle, end, panels);
    EXPECT_EQ(profile.size(), 5 * panels + 1);
    EXPECT_EQ(profile.axial_positions()[3 * panels], 0.0);
    EXPECT_RELATIVE(profile.radii()[3 * panels], 0.05, 1.0e-15);
    EXPECT_RELATIVE(
      profile.radii()[2 * panels], up.end_radius(), 1.0e-14);
    EXPECT_RELATIVE(
      profile.arc_lengths()[panels], chamber.cylinder_length(), 1.0e-13);
    errors.push_back(profile.surface_area() / exact - 1.0);
  }
  EXPECT_LT(std::abs(errors[1]), 1.0e-4);
  EXPECT_NEAR(errors[0] / errors[1], 4.0, 0.05);
  EXPECT_EQ(
    refused([&]
    {
      WallProfile<double>::from_chamber(chamber_of(0.051), nozzle, end, 4);
    }),
    "throat radius of the chamber");
  EXPECT_EQ(
    refused([&]
    {
      WallProfile<double>::from_chamber(chamber, nozzle, 9.0, 4);
    }),
    "end of the cooled nozzle");
}

/// What the gas flow has to keep: mass, rho u A, and energy. The throat is
/// where the wall gets the most heat.
TEST(GasSideTests, FlowKeepsMassAndHeatsTheThroatMost)
{
  const MethaneChamber chamber {8};
  const double gamma {1.15};
  double most {0.0};
  double where {1.0};
  double last_temperature {3600.0};
  for (std::size_t i {0}; i < chamber.profile.size(); ++i)
  {
    const GasStation<double>& station {chamber.gas.stations()[i]};
    const double area {pi * std::pow(chamber.profile.radii()[i], 2)};
    // rho u = p M (gamma / (R T))^(1/2); at the throat of a choked nozzle
    // p_c / (R T_0)^(1/2) times a function of gamma, so R drops out.
    const double flow {station.static_pressure * station.mach_number *
      std::sqrt(gamma / station.static_temperature) * area};
    const double choked {1.0e7 * std::sqrt(gamma / 3600.0) *
      std::pow(2.0 / (gamma + 1.0), (gamma + 1.0) / (2.0 * (gamma - 1.0))) *
      pi * 0.05 * 0.05};
    EXPECT_RELATIVE(flow, choked, 1.0e-10);
    EXPECT_LE(station.adiabatic_wall_temperature, last_temperature);
    EXPECT_GT(station.adiabatic_wall_temperature, station.static_temperature);
    last_temperature = station.adiabatic_wall_temperature;
    if (chamber.gas.heat_flux(i, 800.0) > most)
    {
      most = chamber.gas.heat_flux(i, 800.0);
      where = chamber.profile.axial_positions()[i];
    }
  }
  EXPECT_NEAR(where, 0.0, 0.02);
  EXPECT_EQ(
    refused([]
    {
      BartzGasSide<double> {
        WallProfile<double> {{{-0.1, 0.06}, {0.0, 0.051}}}, bartz()};
    }),
    "wall radius against the throat radius");
}

/// The film as the solution of its own differential equation. Without mixing
/// (12.1) is dT/ds = h_g (T_aw - T) / (w c_p); the correlation differs from it
/// by the onset and by a factor on the exponent, the same everywhere.
TEST(FilmCoolingTests, DecayIsThatOfAHeatedStream)
{
  const FilmSlot<double> slot {8.0, 2.0e-3, 500.0, 3500.0, 40.0, 1.0e-6, 250.0};
  const double velocity_ratio {250.0 / (8.0 / (40.0 * 2.0e-3))};
  EXPECT_RELATIVE(slot.film_velocity(), 100.0, 1.0e-14);
  const double factor {std::pow(2.0e-3 * 250.0 / 1.0e-6, 0.125) *
    (1.0 + 0.4 * std::atan(velocity_ratio - 1.0))};
  const double coefficient {9000.0};
  const auto slope = [&](const double, const std::array<double, 1>& y)
  {
    return std::array<double, 1> {
      factor * coefficient * (3400.0 - y[0]) / (8.0 * 3500.0)};
  };
  const double onset {0.04 * 8.0 * 3500.0 / coefficient};
  for (const double beyond : {0.05, 0.3})
  {
    EXPECT_RELATIVE(
      slot.adiabatic_wall_temperature(
        3400.0, coefficient * (onset + beyond)),
      (integrate<1>(slope, {500.0}, beyond, 1000)[0]),
      1.0e-10);
  }
  EXPECT_EQ(slot.adiabatic_wall_temperature(3400.0, 0.0), 500.0);
  // The two laws of the mixing meet, with a value of one, at equal velocities.
  const auto at_ratio = [&](const double ratio)
  {
    FilmSlot<double> other {slot};
    other.density = 8.0 / (2.0e-3 * 250.0 / ratio);
    return std::log(other.effectiveness(9000.0));
  };
  EXPECT_RELATIVE(at_ratio(1.0 - 1.0e-9), at_ratio(1.0 + 1.0e-9), 1.0e-8);
  EXPECT_RELATIVE(at_ratio(0.5), at_ratio(1.0) * std::exp2(1.5), 1.0e-13);
  EXPECT_RELATIVE(at_ratio(2.0), at_ratio(1.0) * (1.0 + 0.1 * pi), 1.0e-13);
}

/// A film along a nozzle: h_g per width of the slot, which on a wider wall
/// counts more. Its integral by Simpson's rule on the contour itself.
TEST(FilmCoolingTests, CoversTheWallBehindTheSlot)
{
  const FilmSlot<double> slot {
    1.5, 2.0e-3, 400.0, 3500.0, 40.0, 1.0e-6, 250.0};
  const MethaneChamber chamber {32};
  const std::size_t start {64}; // where the cone ends
  const std::size_t throat {96};
  const BartzGasSide<double> filmed {
    chamber.gas.with_film(chamber.profile, slot, start)};
  const auto& up = bell_of(0.05).upstream_arc();
  // Along the arc by its angle, which is 30 degrees at the slot.
  const auto integrand = [&](const double angle)
  {
    const double radius {0.05 + 0.075 * (1.0 - std::cos(angle))};
    const double area_ratio {std::pow(radius / 0.05, 2)};
    return bartz().coefficient(
      subsonic_mach_at_area_ratio(area_ratio, 1.15), area_ratio, 400.0) *
      radius / up.end_radius() * 0.075;
  };
  double integral {0.0};
  const int panels {400};
  const double step {30.0 * degree / panels};
  for (int i {0}; i < panels; ++i)
  {
    integral += step / 6.0 * (integrand(i * step) +
      4.0 * integrand((i + 0.5) * step) + integrand((i + 1.0) * step));
  }
  const double bare {chamber.gas.adiabatic_wall_temperature(throat)};
  EXPECT_LT(slot.effectiveness(integral), 0.9);
  EXPECT_RELATIVE(
    bare - filmed.adiabatic_wall_temperature(throat),
    slot.effectiveness(integral) * (bare - 400.0),
    2.0e-4);
  EXPECT_EQ(filmed.adiabatic_wall_temperature(start), 400.0);
  EXPECT_EQ(
    filmed.adiabatic_wall_temperature(start - 1),
    chamber.gas.adiabatic_wall_temperature(start - 1));
}

TEST(FilmCoolingTests, RefusesAFilmThatCannotBe)
{
  const MethaneChamber chamber {2};
  const FilmSlot<double> slot {8.0, 2.0e-3, 500.0, 3500.0, 40.0, 1.0e-6, 250.0};
  FilmSlot<double> backward {slot};
  backward.mass_flow_per_width = -8.0;
  EXPECT_EQ(
    refused([&] { chamber.gas.with_film(chamber.profile, backward, 0); }),
    "film mass flow per width");
  EXPECT_THROW(
    chamber.gas.with_film(chamber.profile, slot, chamber.profile.size()),
    Error::StationCountMismatch);
}

/// Radiation is an addition that a gas side carries along, and more than
/// nothing for steam alone.
TEST(GasSideTests, RadiationIsAdded)
{
  const MethaneChamber chamber {2};
  const BartzGasSide<double> shining {
    chamber.gas.with_radiation(chamber.profile, 0.4, 0.1)};
  const GasStation<double>& station {chamber.gas.stations()[0]};
  const double expected {gas_radiative_heat_flux(
    station.static_temperature,
    0.4 * station.static_pressure,
    0.1 * station.static_pressure,
    chamber.profile.radii()[0])};
  EXPECT_GT(expected, 1.0e6);
  EXPECT_RELATIVE(
    shining.heat_flux(0, 900.0) - chamber.gas.heat_flux(0, 900.0),
    expected,
    1.0e-9);
  EXPECT_EQ(
    refused([&] { chamber.gas.with_radiation(chamber.profile, 1.4, 0.0); }),
    "steam mole fraction");
}

} // namespace LiquidRocketEngineCooling
} // namespace GoogleUnitTests
