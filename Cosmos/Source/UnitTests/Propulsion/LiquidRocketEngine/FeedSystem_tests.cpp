//------------------------------------------------------------------------------
/// \file FeedSystem_tests.cpp
/// \brief Tank, pressurization, feed line and pogo against the physics they
///   stand for.
///
/// Derivation: documents/derivations/PropellantFeedSystem.md; an equation
/// number in parentheses is one of that note. The Rust twin is tested with
/// closed forms, integrals and an eigenvalue solver. The questions here are
/// others: does the entropy of a gas return on a closed path, does heat only
/// flow downhill at the surface of the liquid, where does the energy of a
/// neutral vibration come from and go to, what may a change of scale not
/// change.
///
/// Heat transfer coefficients, losses and every constant of the pogo loops are
/// invented to exercise the equations.
//------------------------------------------------------------------------------
#include "Numerical/ODE/StateVector.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/Expulsion.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/FeedLine.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/FeedSystemError.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/LineDynamics.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/Pogo.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/Polynomial.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/PressurizedTank.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/StoredGas.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/TankShape.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/UllageGas.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Substances.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <optional>
#include <type_traits>
#include <vector>

using namespace Propulsion::LiquidRocketEngine::FeedSystem;

using Propulsion::LiquidRocketEngine::Propellants::FluidState;
using Propulsion::LiquidRocketEngine::Propellants::PropellantError;
using Propulsion::LiquidRocketEngine::Propellants::ReferenceFluid;
using Propulsion::LiquidRocketEngine::Propellants::Saturation;
using Propulsion::LiquidRocketEngine::Propellants::methane;
using Propulsion::LiquidRocketEngine::Propellants::oxygen;

namespace GoogleUnitTests
{
namespace LiquidRocketEngineFeedSystem
{

using Complex = std::complex<double>;
using Error = FeedSystemError<double>;
using Fluid = ReferenceFluid<double>;
using Vapor = FluidVapor<double, Fluid>;
using Gas = CovolumeGas<double>;

constexpr double pi {std::numbers::pi};
constexpr double nan_value {std::numeric_limits<double>::quiet_NaN()};
constexpr double infinity {std::numeric_limits<double>::infinity()};

#define EXPECT_RELATIVE(computed, expected, tolerance) \
  EXPECT_NEAR(computed, expected, (tolerance) * std::abs(expected))

/// A linear congruential generator, so that every run asks the same questions.
class Uniform
{
  public:

    double between(const double low, const double high)
    {
      state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
      return low + (high - low) *
        (static_cast<double>(state_ >> 11) / 9007199254740992.0);
    }

  private:

    std::uint64_t state_ {2718281828ULL};
};

const Fluid& liquid_oxygen()
{
  static const Fluid fluid {oxygen<double>()};
  return fluid;
}

const Fluid& liquid_methane()
{
  static const Fluid fluid {methane<double>()};
  return fluid;
}

//------------------------------------------------------------------------------
// The shape of the tank
//------------------------------------------------------------------------------

/// Archimedes: a cap of height h of a sphere has the volume
/// pi h^2 (3 R - h) / 3 and the area of the cylinder around it, 2 pi R h.
TEST(FeedSystemTests, SphericalTankObeysArchimedes)
{
  const double r {1.7};
  const TankShape<double> sphere {r, r, 0.0, r};
  EXPECT_RELATIVE(sphere.capacity(), 4.0 / 3.0 * pi * r * r * r, 1.0e-15);
  EXPECT_RELATIVE(sphere.wall_area(), 4.0 * pi * r * r, 1.0e-15);
  for (int i {0}; i <= 40; ++i)
  {
    const double h {2.0 * r * i / 40.0};
    EXPECT_NEAR(
      sphere.volume_below(h),
      pi * h * h * (3.0 * r - h) / 3.0,
      2.0e-15 * sphere.capacity());
    EXPECT_NEAR(
      sphere.wetted_wall_area(h),
      2.0 * pi * r * h,
      2.0e-15 * sphere.wall_area());
    EXPECT_NEAR(
      sphere.free_surface_area(h),
      pi * h * (2.0 * r - h),
      1.0e-14);
  }
}

/// The areas of whole spheroids in terms of their eccentricity, and a part of
/// one with the eccentric angle as the variable instead of the height.
TEST(FeedSystemTests, DomesHaveTheAreaOfASpheroid)
{
  for (const double b : {0.02, 0.4, 1.99, 2.0, 2.01, 5.0, 60.0})
  {
    const double r {2.0};
    const TankShape<double> spheroid {r, b, 0.0, b};
    double expected {4.0 * pi * r * r};
    if (b < r)
    {
      const double e {std::sqrt((1.0 - b / r) * (1.0 + b / r))};
      expected = 2.0 * pi * (r * r + b * b * std::atanh(e) / e);
    }
    else if (b > r)
    {
      const double e {std::sqrt((1.0 - r / b) * (1.0 + r / b))};
      expected = 2.0 * pi * (r * r + r * b * std::asin(e) / e);
    }
    // The closed forms lose digits next to the sphere.
    EXPECT_RELATIVE(spheroid.wall_area(), expected, 3.0e-14) << b;

    for (const double depth : {0.1, 0.5, 0.9})
    {
      // From the apex to the angle where the depth is reached.
      const double end {std::acos(1.0 - depth)};
      const int pieces {4000};
      double area {0.0};
      for (int i {0}; i < pieces; ++i)
      {
        const double t {end * (i + 0.5) / pieces};
        area += 2.0 * pi * r * std::sin(t) *
          std::hypot(r * std::cos(t), b * std::sin(t)) * end / pieces;
      }
      EXPECT_RELATIVE(spheroid.wetted_wall_area(depth * b), area, 2.0e-6)
        << b << " " << depth;
      EXPECT_RELATIVE(
        spheroid.wall_area() - spheroid.wetted_wall_area((2.0 - depth) * b),
        area,
        2.0e-6) << b << " " << depth;
    }
  }
}

/// Liquid at rest presses on the wall with its weight and no more, whatever the
/// shape of the tank: int rho g (h - z) dA_z = rho g V. dA_z is minus the
/// change of the open section, so the inverse sections of a common bulkhead are
/// tested with the volume.
TEST(FeedSystemTests, WallCarriesTheWeightOfTheLiquid)
{
  const std::vector<TankShape<double>> tanks {
    {2.0, 1.2, 3.0, 0.8},
    {2.0, -1.2, 3.0, 0.8},
    {2.0, 1.2, 3.0, -0.8},
    {2.0, -1.2, 2.0, -0.8},
    {2.0, 0.0, 3.0, 0.8}};
  for (const TankShape<double>& tank : tanks)
  {
    for (const double share : {0.03, 0.2, 0.5, 0.8, 0.97})
    {
      const double h {share * tank.height()};
      const int pieces {200000};
      const double dz {h / pieces};
      // The plate or rim at the lowest point carries the whole depth.
      double upward {h * tank.free_surface_area(0.0)};
      double open {tank.free_surface_area(0.0)};
      for (int i {0}; i < pieces; ++i)
      {
        const double next {tank.free_surface_area((i + 1) * dz)};
        upward += (h - (i + 0.5) * dz) * (next - open);
        open = next;
      }
      EXPECT_RELATIVE(tank.volume_below(h), upward, 1.0e-9) << share;
    }
  }
}

TEST(FeedSystemTests, LevelInvertsVolumeUpToTheLastDrop)
{
  Uniform random {};
  for (int i {0}; i < 2000; ++i)
  {
    const double lower {random.between(-1.0, 3.0)};
    const double upper {random.between(-1.0, 3.0)};
    const TankShape<double> tank {
      random.between(0.5, 5.0),
      lower,
      std::max(0.0, -lower) + std::max(0.0, -upper) +
        random.between(0.0, 4.0),
      upper};
    const double share {std::pow(10.0, random.between(-12.0, 0.0))};
    const double volume {share * tank.capacity()};
    // Little liquid keeps its digits, and so does little gas.
    EXPECT_RELATIVE(
      tank.volume_below(tank.level_at_volume(volume)),
      volume,
      2.0e-14);
    const TankShape<double> upside_down {
      tank.radius(), upper, tank.barrel_length(), lower};
    EXPECT_NEAR(
      tank.level_under_gas(volume),
      tank.height() - upside_down.level_at_volume(volume),
      1.0e-15 * tank.height());
  }
  const TankShape<double> tank {2.0, 1.2, 3.0, -0.8};
  EXPECT_EQ(tank.level_at_volume(-1.0), 0.0);
  EXPECT_EQ(tank.level_at_volume(1.0e9), tank.height());
  EXPECT_EQ(tank.volume_below(-1.0), 0.0);
  EXPECT_EQ(tank.volume_below(100.0), tank.capacity());
  EXPECT_EQ(tank.free_surface_area(-0.1), 0.0);
  EXPECT_EQ(tank.free_surface_area(100.0), 0.0);
  EXPECT_EQ(tank.wetted_wall_area(0.0), 0.0);
  EXPECT_RELATIVE(tank.wetted_wall_area(100.0), tank.wall_area(), 1.0e-15);
}

/// Two tanks on both sides of one bulkhead fill the envelope.
TEST(FeedSystemTests, CommonBulkheadSplitsTheEnvelope)
{
  const TankShape<double> below {4.5, 2.0, 9.0, 1.5};
  const TankShape<double> above {4.5, -1.5, 12.0, 2.5};
  const TankShape<double> envelope {4.5, 2.0, 21.0, 2.5};
  EXPECT_RELATIVE(
    below.capacity() + above.capacity(),
    envelope.capacity(),
    1.0e-15);
  // The liquid above the bulkhead wets it from the rim down, that below from
  // the rim up.
  for (const double h : {0.0, 0.01, 0.4, 1.2, 1.5, 3.0})
  {
    const double wall {2.0 * pi * 4.5 * h};
    const double inside {
      below.wetted_wall_area(below.barrel_top() + std::min(h, 1.5)) -
      below.wetted_wall_area(below.barrel_top())};
    EXPECT_NEAR(
      above.wetted_wall_area(h), wall + inside, 1.0e-13 * above.wall_area());
    // The same tank upside down: what is wetted is dry.
    const TankShape<double> reversed {4.5, 2.5, 12.0, -1.5};
    EXPECT_NEAR(
      above.wall_area() - reversed.wetted_wall_area(reversed.height() - h),
      h > 0.0 ? wall + inside : 0.0,
      1.0e-13 * above.wall_area());
  }
  EXPECT_RELATIVE(
    below.wetted_wall_area(below.height()) +
      above.wetted_wall_area(above.height()),
    envelope.wall_area() + 2.0 * (below.wall_area() -
      below.wetted_wall_area(below.barrel_top())),
    1.0e-14);
  const TankShape<double> sized {TankShape<double>::with_capacity(
    above.capacity(), 4.5, -1.5, 2.5)};
  EXPECT_RELATIVE(sized.barrel_length(), 12.0, 1.0e-14);
  EXPECT_RELATIVE(
    TankShape<double>::with_capacity(envelope.capacity(), 4.5, 2.0, 2.5)
      .barrel_length(),
    21.0,
    1.0e-14);
}

/// A flat end gets wet all at once.
TEST(FeedSystemTests, FlatEndsArePlates)
{
  const TankShape<double> can {1.5, 0.0, 4.0, 0.0};
  const double plate {pi * 2.25};
  EXPECT_EQ(can.wetted_wall_area(0.0), 0.0);
  EXPECT_RELATIVE(can.wetted_wall_area(1.0), plate + 3.0 * pi, 1.0e-14);
  EXPECT_RELATIVE(can.wetted_wall_area(4.0), 2.0 * plate + 12.0 * pi, 1.0e-14);
  EXPECT_RELATIVE(can.free_surface_area(1.0e-9), plate, 1.0e-15);
}

TEST(FeedSystemTests, ImpossibleTanksAreRefused)
{
  using Tank = TankShape<double>;
  EXPECT_THROW((Tank {0.0, 1.0, 1.0, 1.0}), Error::InvalidArgument);
  EXPECT_THROW((Tank {1.0, nan_value, 1.0, 1.0}), Error::InvalidArgument);
  EXPECT_THROW((Tank {1.0, 1.0, -1.0, 1.0}), Error::InvalidArgument);
  EXPECT_THROW((Tank {1.0, 1.0, infinity, 1.0}), Error::InvalidArgument);
  EXPECT_THROW((Tank {1.0, 0.0, 0.0, 0.0}), Error::InvalidArgument);
  EXPECT_THROW(
    (Tank::with_capacity(0.1, 1.0, 1.0, 1.0)), Error::InvalidArgument);
  try
  {
    const Tank tank {1.0, -1.0, 1.5, -1.0};
    ADD_FAILURE() << tank.height();
  }
  catch (const Error::DomesDoNotFit& error)
  {
    EXPECT_EQ(error.barrel_length, 1.5);
    EXPECT_EQ(error.needed_length, 2.0);
  }
  // Two domes may touch.
  EXPECT_NO_THROW((Tank {1.0, -1.0, 2.0, -1.0}));
}

//------------------------------------------------------------------------------
// Gases
//------------------------------------------------------------------------------

/// The integral of ds = (du + p dv) / T along a straight line in temperature
/// and density, by Simpson's rule on the slopes that the balances use.
template <typename AnyGas>
double entropy_change(
  const AnyGas& gas,
  const std::array<double, 2>& from,
  const std::array<double, 2>& to)
{
  const int pieces {200};
  const double dt {(to[0] - from[0]) / pieces};
  const double dr {(to[1] - from[1]) / pieces};
  const auto slope = [&](const double x)
  {
    const GasState<double> s {
      gas.state_at_density(from[0] + x * dt, from[1] + x * dr)};
    // T ds = c_v dT - T p_T / rho^2 drho.
    return s.isochoric_heat_capacity * dt / s.temperature -
      s.thermal_pressure_coefficient * dr / s.density;
  };
  double sum {0.0};
  for (int i {0}; i < pieces; ++i)
  {
    sum += (slope(i) + 4.0 * slope(i + 0.5) + slope(i + 1.0)) / 6.0;
  }
  return sum;
}

/// Entropy returns on a closed path only if c_v and p_T belong to one energy
/// function: d c_v / d v = T p_TT.
template <typename AnyGas>
void expect_no_entropy_on_a_loop(
  const AnyGas& gas,
  const double t0,
  const double t1,
  const double r0,
  const double r1)
{
  const double loop {
    entropy_change(gas, {t0, r0}, {t1, r0}) +
    entropy_change(gas, {t1, r0}, {t1, r1}) +
    entropy_change(gas, {t1, r1}, {t0, r0})};
  const double size {std::abs(entropy_change(gas, {t0, r0}, {t1, r0}))};
  EXPECT_NEAR(loop, 0.0, 1.0e-8 * size);
}

TEST(FeedSystemTests, EntropyOfAGasReturnsOnAClosedPath)
{
  expect_no_entropy_on_a_loop(Gas::helium(), 80.0, 400.0, 5.0, 60.0);
  const Vapor oxygen_vapor {liquid_oxygen()};
  expect_no_entropy_on_a_loop(oxygen_vapor, 130.0, 320.0, 4.0, 40.0);
  const Vapor methane_vapor {liquid_methane()};
  expect_no_entropy_on_a_loop(methane_vapor, 150.0, 330.0, 2.0, 20.0);
}

/// The three doors to a state lead to the same one, h - u = p v, and the slopes
/// are the slopes.
template <typename AnyGas>
void expect_consistent_states(
  const AnyGas& gas,
  const double temperature,
  const double density)
{
  const GasState<double> s {gas.state_at_density(temperature, density)};
  EXPECT_RELATIVE(
    s.specific_enthalpy - s.specific_internal_energy,
    s.pressure / density,
    1.0e-9);
  EXPECT_RELATIVE(
    gas.state_at_pressure(temperature, s.pressure).density, density, 1.0e-9);
  const GasState<double> throttled {
    gas.state_at_enthalpy(s.specific_enthalpy, s.pressure)};
  EXPECT_RELATIVE(throttled.temperature, temperature, 1.0e-9);
  EXPECT_RELATIVE(throttled.density, density, 1.0e-9);
  const double dt {1.0e-3 * temperature};
  const double dr {1.0e-3 * density};
  const auto pressure = [&](const double t, const double r)
  {
    return gas.state_at_density(t, r).pressure;
  };
  EXPECT_RELATIVE(
    s.thermal_pressure_coefficient * density,
    (pressure(temperature + dt, density) -
      pressure(temperature - dt, density)) / (2.0 * dt),
    2.0e-5);
  EXPECT_RELATIVE(
    s.pressure_density_derivative,
    (pressure(temperature, density + dr) -
      pressure(temperature, density - dr)) / (2.0 * dr),
    2.0e-5);
}

TEST(FeedSystemTests, StatesOfAGasAreConsistent)
{
  expect_consistent_states(Gas::helium(), 120.0, 45.0);
  expect_consistent_states(Vapor {liquid_oxygen()}, 130.0, 12.0);
  expect_consistent_states(Vapor {liquid_oxygen()}, 300.0, 6.0);
  expect_consistent_states(Vapor {liquid_methane()}, 160.0, 5.0);
}

/// CoolProp 8.1.0, helium: B(293.15 K) = 11.86515 cm^3/mol; compressibility at
/// 20 MPa 1.095169 at 293.15 K and 1.192727 at 150 K; 305.2268 K after
/// throttling from 293.15 K and 20 MPa to 0.5 MPa.
TEST(FeedSystemTests, HeliumIsAsGoodAsItsDocumentationSays)
{
  const Gas helium {Gas::helium()};
  const auto compressibility = [&helium](const double t)
  {
    return 2.0e7 / (helium.state_at_pressure(t, 2.0e7).density *
      helium.gas_constant() * t);
  };
  EXPECT_NEAR(compressibility(293.15) / 1.095169 - 1.0, 0.0020, 2.0e-4);
  EXPECT_NEAR(compressibility(150.0) / 1.192727 - 1.0, -0.0021, 2.0e-4);
  const double enthalpy {
    helium.state_at_pressure(293.15, 2.0e7).specific_enthalpy};
  const double warming {
    helium.state_at_enthalpy(enthalpy, 5.0e5).temperature - 293.15};
  EXPECT_NEAR(warming, 11.13, 0.01);
  EXPECT_NEAR(305.2268 - 293.15, warming, 1.0);
}

TEST(FeedSystemTests, GasThatWouldBeLiquidIsRefused)
{
  const Vapor vapor {liquid_oxygen()};
  const Saturation<double> line {vapor.saturation(5.0e5)};
  // CoolProp 8.1.0: oxygen boils at 108.8062 K under 5 bar.
  EXPECT_NEAR(line.temperature, 108.8062, 1.0e-3);
  const double t {line.temperature};
  const double saturated {line.vapor.density};
  EXPECT_NO_THROW(vapor.state_at_density(t, saturated));
  EXPECT_THROW(
    vapor.state_at_density(t, 1.001 * saturated), Error::VaporCondenses);
  EXPECT_THROW(
    vapor.state_at_density(t, line.liquid.density), Error::VaporCondenses);
  EXPECT_THROW(vapor.state_at_pressure(90.0, 5.0e5), Error::VaporCondenses);
  EXPECT_THROW(
    vapor.state_at_enthalpy(
      0.5 * (line.vapor.specific_enthalpy + line.liquid.specific_enthalpy),
      5.0e5),
    PropellantError<double>::TwoPhase);
  EXPECT_THROW(vapor.state_at_density(150.0, 0.0), Error::InvalidArgument);
  EXPECT_THROW(
    vapor.state_at_density(20.0, 1.0),
    PropellantError<double>::TemperatureOutOfRange);
  const Gas helium {Gas::helium()};
  EXPECT_THROW(
    helium.state_at_density(300.0, 1.0 / helium.covolume()),
    Error::InvalidArgument);
  EXPECT_THROW(helium.state_at_density(-1.0, 1.0), Error::InvalidArgument);
  EXPECT_THROW(helium.state_at_pressure(300.0, nan_value),
    Error::InvalidArgument);
  EXPECT_THROW((Gas {2077.0, 0.0, 0.0}), Error::InvalidArgument);
  const NoVapor<double> none {};
  EXPECT_THROW(none.state_at_density(300.0, 1.0), Error::NoVapor);
  EXPECT_THROW(none.state_at_pressure(300.0, 1.0), Error::NoVapor);
  EXPECT_THROW(none.state_at_enthalpy(300.0, 1.0), Error::NoVapor);
  EXPECT_THROW(none.saturation(1.0), Error::NoVapor);
}

//------------------------------------------------------------------------------
// The ullage
//------------------------------------------------------------------------------

template <typename AnyVapor>
using Tank = PressurizedTank<double, Gas, AnyVapor>;

const Gas& helium()
{
  static const Gas gas {Gas::helium()};
  return gas;
}

const Vapor& oxygen_vapor()
{
  static const Vapor vapor {liquid_oxygen()};
  return vapor;
}

const TankShape<double> small_tank {2.0, 1.2, 6.0, 1.2};

Tank<Vapor> oxygen_tank(const UllageHeatTransfer<double>& heat_transfer)
{
  return Tank<Vapor> {
    small_tank,
    StoredLiquid<double>::of(liquid_oxygen(), 90.0, 5.0e5),
    heat_transfer,
    helium(),
    oxygen_vapor()};
}

/// The rate at which a function of the state changes along its rates, from a
/// central difference.
template <typename Function>
double rate_along(
  const TankState<double>& state,
  const TankState<double>& rates,
  const double time,
  const Function& f)
{
  return (f(state.add_scaled(time, rates)) - f(state.add_scaled(-time, rates)))
    / (2.0 * time);
}

/// (3.12) at one moment instead of over a run: what gas, wall and liquid gain
/// is what the streams bring, with both gases, a vent and all heat transfers.
TEST(FeedSystemTests, NothingIsLostAtTheBoundaryOfTheUllage)
{
  Uniform random {};
  for (int i {0}; i < 25; ++i)
  {
    const Tank<Vapor> tank {oxygen_tank({
      random.between(1.0, 60.0),
      random.between(0.0, 30.0),
      random.between(0.0, 3000.0),
      random.between(5.0e3, 5.0e4)})};
    const double pressure {random.between(2.0e5, 6.0e5)};
    TankState<double> state {tank.initial_state(
      random.between(1.0e4, 9.0e4),
      random.between(125.0, 300.0),
      pressure,
      pressure * random.between(0.2, 0.9))};
    state.wall_excess_energy = random.between(0.0, 1.0e7);
    const TankCondition<double> condition {tank.condition(state)};
    EXPECT_RELATIVE(condition.pressure, pressure, 1.0e-9);
    const UllageExchange<double> exchange {tank.exchange(state, condition)};
    const TankFlows<double> flows {
      random.between(0.0, 900.0),
      random.between(0.0, 3.0),
      {i % 2 == 0 ? PressurantSpecies::Foreign :
          PressurantSpecies::PropellantVapor,
        random.between(0.0, 8.0),
        random.between(-1.0e5, 3.0e5)}};
    const TankRates<double> rates {
      tank.rates(state, condition, exchange, flows)};

    const double time {1.0e-4};
    const double stored {rate_along(
      state,
      rates.state,
      time,
      [&tank](const TankState<double>& s)
      {
        return tank.energy(s, tank.condition(s));
      })};
    const double gas_mass {state.pressurant_mass + state.vapor_mass};
    const double vented {
      (state.pressurant_mass * condition.pressurant->specific_enthalpy +
        state.vapor_mass * condition.vapor->specific_enthalpy) / gas_mass};
    const double brought {
      flows.pressurant.mass_flow * flows.pressurant.specific_enthalpy -
      flows.vent_outflow * vented -
      flows.liquid_outflow * tank.liquid().specific_enthalpy() -
      state.liquid_mass / tank.liquid().density() * rates.pressure_rate};
    const double scale {
      std::abs(flows.liquid_outflow * tank.liquid().specific_enthalpy()) +
      std::abs(exchange.heat_to_liquid) + std::abs(exchange.heat_to_wall) +
      1.0e5};
    EXPECT_NEAR(stored, brought, 1.0e-6 * scale);

    // The pressure rate is the rate of the pressure.
    EXPECT_NEAR(
      rate_along(
        state,
        rates.state,
        time,
        [&tank](const TankState<double>& s)
        {
          return tank.condition(s).pressure;
        }),
      rates.pressure_rate,
      1.0e-5 * std::abs(rates.pressure_rate) + 0.05);

    EXPECT_NEAR(
      rates.state.pressurant_mass + rates.state.vapor_mass +
        rates.state.liquid_mass,
      flows.pressurant.mass_flow - flows.vent_outflow - flows.liquid_outflow,
      1.0e-12 * (1.0 + flows.liquid_outflow));
    // The heat balance of the surface, (3.10).
    EXPECT_NEAR(
      exchange.heat_to_surface + exchange.condensation *
        (exchange.surface_vapor_enthalpy - exchange.surface_liquid_enthalpy),
      exchange.heat_to_liquid,
      1.0e-9 * (std::abs(exchange.heat_to_liquid) + 1.0));
  }
}

/// The second law. The gas above a surface at T_s loses the entropy q_g / T_s
/// with the heat and m_c s_v(T_s) with the vapor. Whatever else its entropy
/// does was produced in the film, and that is never negative. A film that
/// ignores the heat carried by the vapor fails here, and so does any wrong sign
/// between gas, surface and liquid.
TEST(FeedSystemTests, FilmOnlyProducesEntropy)
{
  Uniform random {};
  const Fluid& fluid {liquid_oxygen()};
  int strong {0};
  for (int i {0}; i < 60; ++i)
  {
    const Tank<Vapor> tank {oxygen_tank({
      0.0,
      std::pow(10.0, random.between(-1.0, 2.0)),
      std::pow(10.0, random.between(0.0, 4.0)),
      1.0e4})};
    const double pressure {random.between(1.2e5, 8.0e5)};
    const Saturation<double> line {fluid.saturation_at_pressure(pressure)};
    const TankState<double> state {tank.initial_state(
      6.0e4,
      line.temperature + std::pow(10.0, random.between(-1.0, 2.2)),
      pressure,
      pressure)};
    const TankCondition<double> condition {tank.condition(state)};
    const UllageExchange<double> exchange {tank.exchange(state, condition)};
    // No liquid leaves: the ullage shrinks only as the liquid grows.
    const TankRates<double> rates {tank.rates(
      state,
      condition,
      exchange,
      {0.0, 0.0, {PressurantSpecies::PropellantVapor, 0.0, 0.0}})};
    const double gained {rate_along(
      state,
      rates.state,
      1.0e-3 / (1.0 + std::abs(exchange.condensation)),
      [&](const TankState<double>& s)
      {
        const TankCondition<double> c {tank.condition(s)};
        return s.vapor_mass *
          fluid.state(s.gas_temperature, c.pressure).specific_entropy;
      })};
    const double lost {
      exchange.heat_to_surface / exchange.surface_temperature +
      exchange.condensation * line.vapor.specific_entropy};
    const double scale {
      std::abs(exchange.heat_to_surface) / exchange.surface_temperature +
      std::abs(exchange.condensation) * line.latent_heat() /
        exchange.surface_temperature};
    EXPECT_GE(gained + lost, -1.0e-6 * scale) << i;
    const double heat_without_flow {
      tank.heat_transfer().gas_to_surface() * condition.free_surface_area *
      (state.gas_temperature - exchange.surface_temperature)};
    strong += exchange.heat_to_surface > 3.0 * heat_without_flow ? 1 : 0;
  }
  // The cases do reach condensation that dominates conduction.
  EXPECT_GT(strong, 5);
}

/// The film of (3.10a) as a boundary value problem, integrated through the
/// layer: k T' + j c (T - T_s) = k T'(0).
TEST(FeedSystemTests, FilmFactorSolvesTheEnergyEquationOfTheFilm)
{
  for (const double phi : {-6.0, -1.0, -0.02, -0.0099, 0.0099, 0.5, 4.0, 20.0})
  {
    // T' at the surface is guessed as one; the rise across the film follows.
    const int pieces {20000};
    double rise {0.0};
    const double h {1.0 / pieces};
    for (int i {0}; i < pieces; ++i)
    {
      const double k1 {1.0 - phi * rise};
      const double k2 {1.0 - phi * (rise + 0.5 * h * k1)};
      rise += h * k2;
    }
    EXPECT_RELATIVE(film_factor(phi), 1.0 / rise, 1.0e-6) << phi;
  }
  EXPECT_EQ(film_factor(0.0), 1.0);
  EXPECT_EQ(film_factor(-1.0e4), 0.0);
  EXPECT_EQ(film_factor(1.0e4), 1.0e4);
  EXPECT_RELATIVE(film_factor(0.01f), film_factor(0.00999999f), 1.0e-6f);
  // B(phi) - B(-phi) = phi, on both sides of the end of the series, and
  // B(phi) + B(-phi) = phi coth(phi / 2).
  for (const double phi : {1.0e-6, 0.00999, 0.01001, 0.3})
  {
    EXPECT_NEAR(film_factor(phi) - film_factor(-phi), phi, 4.0e-16);
    EXPECT_NEAR(
      film_factor(phi) + film_factor(-phi),
      phi / std::tanh(phi / 2.0),
      1.0e-15);
  }
}

/// Conduction without mass flow is the limit of a large latent heat, and with
/// no conduction in the gas the liquid alone decides.
TEST(FeedSystemTests, CondensationInItsLimits)
{
  const double pressure {5.0e5};
  const Saturation<double> line {oxygen_vapor().saturation(pressure)};
  const auto exchange_of = [&](const double gas, const double liquid)
  {
    const Tank<Vapor> tank {oxygen_tank({0.0, gas, liquid, 1.0e4})};
    const TankState<double> state {
      tank.initial_state(6.0e4, 250.0, pressure, pressure)};
    return tank.exchange(state, tank.condition(state));
  };
  const double area {small_tank.cross_section()};
  const double superheat {
    oxygen_vapor().state_at_pressure(250.0, pressure).specific_enthalpy -
    line.vapor.specific_enthalpy};
  // All of the heat into the liquid comes from vapor that cools on its way.
  const UllageExchange<double> calm {exchange_of(0.0, 500.0)};
  const double heat {500.0 * area * (line.temperature - 90.0)};
  EXPECT_RELATIVE(calm.heat_to_liquid, heat, 1.0e-10);
  EXPECT_RELATIVE(
    calm.condensation, heat / (line.latent_heat() + superheat), 1.0e-10);
  // A tiny conductance is close to none.
  EXPECT_RELATIVE(
    exchange_of(1.0e-6, 500.0).condensation, calm.condensation, 1.0e-6);
  // Without stirring in the liquid all heat of the gas evaporates liquid. The
  // vapor that leaves shields the surface: (3.10b) with q_l = 0 has the
  // solution phi = -ln(1 + superheat / latent heat).
  const UllageExchange<double> warm {exchange_of(10.0, 0.0)};
  const double mean {superheat / (250.0 - line.temperature)};
  EXPECT_RELATIVE(
    warm.condensation,
    -10.0 * area / mean * std::log1p(superheat / line.latent_heat()),
    1.0e-10);
  EXPECT_RELATIVE(
    warm.heat_to_surface, -warm.condensation * line.latent_heat(), 1.0e-12);
}

/// Without heat transfer the vapor that stays in a tank does not change its
/// entropy, whether liquid leaves or gas is vented; the entropy is that of the
/// reference equation of state.
TEST(FeedSystemTests, AdiabaticBlowdownOfVaporIsIsentropic)
{
  const Tank<Vapor> tank {oxygen_tank(UllageHeatTransfer<double>::none())};
  const Expulsion<double, Gas, Vapor> expulsion {
    tank, PressurantSupply<double>::None {}};
  const auto entropy = [&tank](const TankState<double>& s)
  {
    return liquid_oxygen().state(
      s.gas_temperature, tank.condition(s).pressure).specific_entropy;
  };
  const ExpulsionState<double> start {expulsion.start(
    tank.initial_state(7.0e4, 220.0, 6.0e5, 6.0e5), std::nullopt)};
  ExpulsionState<double> state {start};
  for (int i {0}; i < 200; ++i)
  {
    state = expulsion.step(state, 250.0, 1.0, 0.25);
  }
  EXPECT_RELATIVE(state.tank.liquid_mass, 7.0e4 - 250.0 * 50.0, 1.0e-12);
  EXPECT_RELATIVE(
    state.tank.vapor_mass, start.tank.vapor_mass - 50.0, 1.0e-12);
  EXPECT_LT(tank.condition(state.tank).pressure, 4.0e5);
  EXPECT_NEAR(entropy(state.tank), entropy(start.tank), 1.0e-6);
  EXPECT_EQ(state.pressurant_supplied, 0.0);
  EXPECT_TRUE(std::isnan(state.collapse_factor()));
}

/// Perfect gases of any heat capacity, also as the vapor of a liquid.
struct PerfectVapor
{
  Gas gas;

  GasState<double> state_at_density(const double t, const double rho) const
  {
    return gas.state_at_density(t, rho);
  }

  GasState<double> state_at_pressure(const double t, const double p) const
  {
    return gas.state_at_pressure(t, p);
  }

  GasState<double> state_at_enthalpy(const double h, const double p) const
  {
    return gas.state_at_enthalpy(h, p);
  }

  Saturation<double> saturation(const double) const
  {
    throw Error::NoVapor {};
  }
};

/// (3.14a). The first law over the whole expulsion, two equations for the mass
/// that came in and the temperature at the end, solved by substitution. A
/// monatomic gas over a diatomic one does not need the ideal mass.
TEST(FeedSystemTests, AdiabaticExpulsionEndsWhereTheFirstLawSays)
{
  const double pressure {3.0e5};
  const double gas_constant {2077.27};
  const double vapor_constant {259.8};
  const Gas light {gas_constant, 1.5 * gas_constant, 0.0};
  const PerfectVapor heavy {{vapor_constant, 2.5 * vapor_constant, 0.0}};
  const StoredLiquid<double> liquid {90.0, 1140.0, 0.0};
  const Tank<PerfectVapor> tank {
    small_tank, liquid, UllageHeatTransfer<double>::none(), light, heavy};
  // So large that its gas keeps its temperature.
  const GasBottle<double> bottle {1.0e6, 0.0, 300.0};
  const Expulsion<double, Gas, PerfectVapor> expulsion {
    tank,
    PressurantSupply<double>::Stored {
      bottle, Regulator<double> {pressure, 0.05, 0.0}}};
  for (const double temperature : {100.0, 300.0})
  {
    const double v1 {0.3 * small_tank.capacity()};
    const double liquid_mass {liquid.density() * 0.7 * small_tank.capacity()};
    const double outflow {0.95 * liquid_mass / 100.0};
    const ExpulsionResult<double> run {expulsion.drain(
      expulsion.start(
        tank.initial_state(liquid_mass, temperature, pressure, pressure),
        bottle.filled(light, 300.0, 3.0e7)),
      outflow,
      100.0,
      2000)};
    EXPECT_RELATIVE(run.lowest_pressure, pressure, 1.0e-6);

    const double dv {100.0 * outflow / liquid.density()};
    const double v2 {v1 + dv};
    const double vapor_mass {pressure * v1 / (vapor_constant * temperature)};
    // m c_p T_in = 2.5 p V2 - p_g V2 - 2.5 p V1 + p dV, p_g = m R T2 / V2,
    // T2 = p V2 / (m R + m_v R_v): fixed point for m.
    double mass {pressure * dv / (gas_constant * 300.0)};
    double end {0.0};
    for (int i {0}; i < 200; ++i)
    {
      end = pressure * v2 /
        (mass * gas_constant + vapor_mass * vapor_constant);
      mass = (3.5 * pressure * dv - mass * gas_constant * end) /
        (2.5 * gas_constant * 300.0);
    }
    EXPECT_RELATIVE(run.end.pressurant_supplied, mass, 1.0e-4);
    EXPECT_RELATIVE(run.end.tank.gas_temperature, end, 1.0e-4);
    const double ideal {pressure * dv / (gas_constant * 300.0)};
    EXPECT_RELATIVE(run.end.ideal_pressurant, ideal, 1.0e-4);
    EXPECT_NEAR(
      run.end.collapse_factor(), temperature < 200.0 ? 1.135 : 1.0, 1.0e-3);
  }
}

/// While the valve is open the error of the pressure decays as exp(-t / tau),
/// whatever the gas and the heat transfer do. Above the set pressure the valve
/// is shut.
TEST(FeedSystemTests, RegulatorClosesTheErrorExponentially)
{
  const Tank<Vapor> tank {oxygen_tank({20.0, 5.0, 2000.0, 1.0e4})};
  const double enthalpy {
    oxygen_vapor().state_at_pressure(300.0, 5.0e5).specific_enthalpy};
  const double time_constant {0.5};
  const Expulsion<double, Gas, Vapor> expulsion {
    tank,
    PressurantSupply<double>::Autogenous {
      enthalpy, Regulator<double> {5.0e5, time_constant, 0.0}}};
  const ExpulsionState<double> start {expulsion.start(
    tank.initial_state(6.0e4, 150.0, 4.5e5, 4.5e5), std::nullopt)};
  ExpulsionState<double> state {start};
  double last_error {0.0};
  for (const int steps : {50, 100})
  {
    state = start;
    for (int i {0}; i < steps; ++i)
    {
      state = expulsion.step(state, 600.0, 0.0, 1.0 / steps);
    }
    const double error {tank.condition(state.tank).pressure -
      (5.0e5 - 0.5e5 * std::exp(-1.0 / time_constant))};
    EXPECT_NEAR(error, 0.0, 1.0e-2);
    if (last_error != 0.0)
    {
      // Fourth order.
      EXPECT_NEAR(last_error / error, 16.0, 3.0);
    }
    last_error = error;
  }
  // A run knows its extremes: the start, and the end that is closest to the
  // set pressure.
  const ExpulsionResult<double> run {expulsion.drain(start, 600.0, 1.0, 50)};
  EXPECT_RELATIVE(run.lowest_pressure, 4.5e5, 1.0e-12);
  EXPECT_EQ(run.highest_pressure, tank.condition(run.end.tank).pressure);
  const ExpulsionState<double> high {expulsion.start(
    tank.initial_state(6.0e4, 150.0, 5.5e5, 5.5e5), std::nullopt)};
  EXPECT_EQ(expulsion.rates(high, 10.0, 0.0).pressurant_supplied, 0.0);
}

/// Helium that leaves the bottle arrives in the tank, the gas that stays in the
/// bottle keeps its entropy, and the bottle that (4.2) calls for lasts just as
/// long as it should.
TEST(FeedSystemTests, BottleLastsAsLongAsTheFirstLawSays)
{
  const Gas light {2077.27, 1.5 * 2077.27, 0.0};
  const NoVapor<double> none {};
  const double pressure {9.0e5};
  const StoredLiquid<double> liquid {298.0, 810.0, 0.0};
  const Tank<NoVapor<double>> tank {
    small_tank, liquid, UllageHeatTransfer<double>::none(), light, none};
  const double liquid_mass {0.95 * small_tank.capacity() * liquid.density()};
  const double drop {4.0e5};
  const double volume {stored_gas_volume(
    2.1e7,
    pressure + drop,
    pressure,
    0.8 * liquid_mass / liquid.density(),
    light.heat_capacity_ratio())};
  const GasBottle<double> bottle {volume, 0.0, 298.0};
  const Expulsion<double, Gas, NoVapor<double>> expulsion {
    tank,
    PressurantSupply<double>::Stored {
      bottle, Regulator<double> {pressure, 0.2, drop}}};
  const TankState<double> filled {
    tank.initial_state(liquid_mass, 298.0, pressure, 0.0)};
  const ExpulsionState<double> start {
    expulsion.start(filled, bottle.filled(light, 298.0, 2.1e7))};
  const double outflow {0.8 * liquid_mass / 200.0};
  ExpulsionState<double> state {start};
  double time {0.0};
  bool exhausted {false};
  while (!exhausted && time < 400.0)
  {
    try
    {
      state = expulsion.step(state, outflow, 0.0, 0.1);
      time += 0.1;
    }
    catch (const Error::StoredGasExhausted& error)
    {
      exhausted = true;
      EXPECT_NEAR(error.pressure, pressure + drop, 0.01 * error.pressure);
    }
  }
  EXPECT_TRUE(exhausted);
  EXPECT_NEAR(time, 200.0, 0.3);
  EXPECT_NEAR(
    state.bottle.mass + state.tank.pressurant_mass,
    start.bottle.mass + filled.pressurant_mass,
    1.0e-11 * start.bottle.mass);
  EXPECT_NEAR(
    start.bottle.mass - state.bottle.mass,
    state.pressurant_supplied,
    1.0e-11 * start.bottle.mass);
  const auto adiabat = [&](const BottleState<double>& s)
  {
    return s.temperature * std::pow(volume / s.mass, 2.0 / 3.0);
  };
  EXPECT_RELATIVE(adiabat(state.bottle), adiabat(start.bottle), 1.0e-8);
  // The bottle gets colder all the time, so the ideal mass counts gas that is
  // denser than at the start.
  EXPECT_NEAR(state.collapse_factor(), 1.0, 1.0e-3);

  // At a constant temperature the bottle takes up the heat h - u + ... of the
  // gas that expands: G (T_e - T) = m_out T p_T / rho.
  const GasBottle<double> warm {volume, 50.0, 298.0};
  const BottleState<double> cold {start.bottle.mass, 290.0};
  const double balance {50.0 * 8.0 / (290.0 * light.gas_constant())};
  EXPECT_NEAR(
    warm.rates(cold, warm.gas_state(light, cold), balance).temperature,
    0.0,
    1.0e-15);
}

/// RP-1 under helium: heat goes through the surface, nothing condenses.
TEST(FeedSystemTests, LiquidWithoutVaporOnlyTakesHeat)
{
  const NoVapor<double> none {};
  const Tank<NoVapor<double>> tank {
    small_tank,
    {290.0, 810.0, 0.0},
    {10.0, 4.0, 700.0, 2.0e4},
    helium(),
    none};
  const TankState<double> state {
    tank.initial_state(3.0e4, 350.0, 4.0e5, 0.0)};
  const TankCondition<double> condition {tank.condition(state)};
  const UllageExchange<double> exchange {tank.exchange(state, condition)};
  EXPECT_RELATIVE(
    exchange.heat_to_surface,
    4.0 * condition.free_surface_area * 60.0,
    1.0e-12);
  EXPECT_EQ(exchange.heat_to_surface, exchange.heat_to_liquid);
  EXPECT_EQ(exchange.condensation, 0.0);
  const TankRates<double> rates {tank.rates(
    state,
    condition,
    exchange,
    {0.0, 0.0, {PressurantSpecies::Foreign, 0.0, 0.0}})};
  // At rest: m c_v T' is minus the heat, and p V' is zero.
  EXPECT_RELATIVE(
    rates.state.gas_temperature,
    -(exchange.heat_to_wall + exchange.heat_to_surface) /
      (state.pressurant_mass * helium().isochoric_heat_capacity()),
    1.0e-12);
  EXPECT_EQ(rates.state.liquid_excess_energy, exchange.heat_to_liquid);
}

/// CoolProp 8.1.0 with SciPy, in density and volume at exactly constant
/// pressure: oxygen at 5 bar and 300 K, 90 Mg expelled in 100 s, all heat
/// transfers on. The regulator needs a fine step to come that close.
TEST(FeedSystemTests, ExpulsionAgreesWithASecondCalculation)
{
  const Tank<Vapor> tank {oxygen_tank({20.0, 5.0, 2000.0, 2.0e6})};
  const Expulsion<double, Gas, Vapor> expulsion {
    tank,
    PressurantSupply<double>::Autogenous {
      oxygen_vapor().state_at_pressure(300.0, 5.0e5).specific_enthalpy,
      Regulator<double> {5.0e5, 0.1, 0.0}}};
  const ExpulsionResult<double> run {expulsion.drain(
    expulsion.start(
      tank.initial_state(1.05e5, 109.5, 5.0e5, 5.0e5), std::nullopt),
    900.0,
    100.0,
    2000)};
  EXPECT_RELATIVE(run.end.tank.gas_temperature, 261.436717, 2.0e-6);
  EXPECT_RELATIVE(run.end.tank.vapor_mass, 608.895694, 2.0e-6);
  EXPECT_RELATIVE(run.end.tank.liquid_mass, 15147.88548, 2.0e-6);
  EXPECT_RELATIVE(run.end.tank.wall_excess_energy, 16998458.08, 4.0e-6);
  EXPECT_RELATIVE(run.end.tank.liquid_excess_energy, 51843511.87, 4.0e-6);
  EXPECT_RELATIVE(run.end.pressurant_supplied, 685.819403, 2.0e-6);
  EXPECT_RELATIVE(run.end.collapse_factor(), 1.35369296, 2.0e-6);
}

TEST(FeedSystemTests, ImpossiblePressurizationIsRefused)
{
  const Tank<Vapor> tank {oxygen_tank(UllageHeatTransfer<double>::none())};
  EXPECT_THROW(tank.initial_state(1.0e4, 200.0, 3.0e5, 4.0e5),
    Error::InvalidArgument);
  EXPECT_THROW(tank.initial_state(1.0e6, 200.0, 3.0e5, 3.0e5),
    Error::NoUllage);
  EXPECT_THROW(tank.initial_state(-1.0, 200.0, 3.0e5, 3.0e5),
    Error::InvalidArgument);
  TankState<double> state {tank.initial_state(1.0e4, 200.0, 3.0e5, 3.0e5)};
  state.liquid_mass = -1.0;
  EXPECT_THROW(tank.condition(state), Error::TankEmpty);
  state.liquid_mass = nan_value;
  EXPECT_THROW(tank.condition(state), Error::TankEmpty);
  state.liquid_mass = 1.0e4;
  state.vapor_mass = 0.0;
  EXPECT_THROW(tank.condition(state), Error::NoUllage);
  // Below the critical temperature this much is a liquid.
  state.vapor_mass = 1.0e4;
  state.gas_temperature = 130.0;
  EXPECT_THROW(tank.condition(state), Error::VaporCondenses);
  EXPECT_THROW((UllageHeatTransfer<double> {-1.0, 0.0, 0.0, 1.0}),
    Error::InvalidArgument);
  EXPECT_THROW((UllageHeatTransfer<double> {0.0, 0.0, 0.0, 0.0}),
    Error::InvalidArgument);
  EXPECT_THROW(
    StoredLiquid<double>::of(liquid_oxygen(), 150.0, 5.0e5),
    PropellantError<double>::WrongPhase);

  using Supply = PressurantSupply<double>;
  const Regulator<double> regulator {3.0e5, 0.5, 0.0};
  const GasBottle<double> bottle {1.0, 0.0, 300.0};
  const Expulsion<double, Gas, Vapor> stored {
    tank, Supply::Stored {bottle, regulator}};
  const Expulsion<double, Gas, Vapor> blowdown {tank, Supply::None {}};
  state = tank.initial_state(1.0e4, 200.0, 3.0e5, 2.0e5);
  const BottleState<double> gas {bottle.filled(helium(), 300.0, 2.0e7)};
  EXPECT_THROW(stored.start(state, std::nullopt), Error::InvalidArgument);
  EXPECT_THROW(blowdown.start(state, gas), Error::InvalidArgument);
  const ExpulsionState<double> start {stored.start(state, gas)};
  EXPECT_NO_THROW(stored.step(start, 1.0, 0.0, 1.0));
  EXPECT_THROW(stored.step(start, 1.0, 0.0, 1.01), Error::InvalidArgument);
  EXPECT_THROW(stored.step(start, -1.0, 0.0, 0.1), Error::InvalidArgument);
  EXPECT_THROW(stored.step(start, 1.0, -1.0, 0.1), Error::InvalidArgument);
  EXPECT_THROW(stored.step(start, 1.0, 0.0, 0.0), Error::InvalidArgument);
  EXPECT_THROW(stored.drain(start, 1.0, 1.0, 0), Error::InvalidArgument);
  EXPECT_THROW((Expulsion<double, Gas, Vapor> {
    tank, Supply::Autogenous {nan_value, regulator}}), Error::InvalidArgument);
  // The end of the liquid ends the run.
  const Tank<Vapor> nearly_empty {tank};
  const Expulsion<double, Gas, Vapor> last {nearly_empty, Supply::None {}};
  EXPECT_THROW(
    last.drain(last.start(
      nearly_empty.initial_state(100.0, 250.0, 3.0e5, 3.0e5), std::nullopt),
      200.0, 1.0, 10),
    Error::TankEmpty);
  EXPECT_THROW(stored_gas_volume(1.0e7, 1.0e5, 2.0e5, 1.0, 1.4),
    Error::InvalidArgument);
  EXPECT_THROW(stored_gas_volume(1.0e5, 1.0e5, 1.0e5, 1.0, 1.4),
    Error::InvalidArgument);
  // Isothermal: Boyle and Mariotte, p dV = (p_0 - p_g) V_0.
  EXPECT_RELATIVE(
    stored_gas_volume(1.0e7, 1.0e6, 3.0e5, 2.0, 1.0), 6.0 / 90.0, 1.0e-14);
  EXPECT_THROW(stored_gas_volume(1.0e7, 1.0e5, 1.0e5, 1.0, 0.9),
    Error::InvalidArgument);
}

//------------------------------------------------------------------------------
// The feed line
//------------------------------------------------------------------------------

/// Hagen and Poiseuille: 128 mu L Q / (pi D^4), from the parabola of the
/// velocity. No friction factor and no Reynolds number appear.
TEST(FeedSystemTests, SlowFlowIsThatOfHagenAndPoiseuille)
{
  const LineLiquid<double> oil {900.0, 1.2, 0.0};
  const FeedLine<double> pipe {0.05, 7.0, 0.0, 0.0, 0.0};
  for (const double flow : {1.0e-6, 1.0e-3, 0.5})
  {
    const double expected {
      128.0 * 1.2 * 7.0 * (flow / 900.0) / (pi * std::pow(0.05, 4))};
    EXPECT_RELATIVE(pipe.pressure_loss(oil, flow), expected, 1.0e-12);
    EXPECT_EQ(
      pipe.pressure_loss(oil, -flow), -pipe.pressure_loss(oil, flow));
  }
  EXPECT_EQ(pipe.pressure_loss(oil, 0.0), 0.0);
}

/// The law of the wall. With u+ = ln(y+) / kappa + B the friction factor obeys
/// Colebrook's equation, solved here by iteration on 1 / sqrt(f).
TEST(FeedSystemTests, FrictionFollowsTheLawOfTheWall)
{
  double lowest {1.0};
  double highest {-1.0};
  for (const double roughness : {0.0, 1.0e-6, 1.0e-4, 5.0e-3, 0.05})
  {
    for (double reynolds {4000.0}; reynolds <= 1.0e8; reynolds *= 1.3)
    {
      double x {7.0};
      for (int i {0}; i < 100; ++i)
      {
        x = -2.0 * std::log10(roughness / 3.7 + 2.51 * x / reynolds);
      }
      const double difference {
        darcy_friction_factor(reynolds, roughness) * x * x - 1.0};
      lowest = std::min(lowest, difference);
      highest = std::max(highest, difference);
    }
  }
  EXPECT_GT(lowest, -0.007);
  EXPECT_LT(highest, 0.031);
  // It decides between the regimes at a factor of two in Reynolds number.
  EXPECT_RELATIVE(darcy_friction_factor(1000.0, 0.0), 0.064, 1.0e-3);
  EXPECT_RELATIVE(
    static_cast<double>(darcy_friction_factor(3.0e5f, 1.0e-4f)),
    darcy_friction_factor(3.0e5, 1.0e-4),
    2.0e-6);
  EXPECT_RELATIVE(
    static_cast<double>(darcy_friction_factor(20.0f, 0.0f)), 3.2, 1.0e-6);
  // No regime has less friction than the parabola.
  for (double reynolds {1.0}; reynolds < 1.0e5; reynolds *= 1.1)
  {
    EXPECT_GE(
      darcy_friction_factor(reynolds, 0.0) * reynolds, 64.0 * (1.0 - 1.0e-15));
  }
  // A rough pipe in the pressure loss: von Karman and Prandtl's
  // 1 / sqrt(f) = -2 log10(k / (3.7 D)).
  const LineLiquid<double> thin {1000.0, 1.0e-6, 0.0};
  for (const double height : {1.0e-4, 1.0e-3})
  {
    const FeedLine<double> rough {0.25, 40.0, height, 0.0, 0.0};
    const double speed {5.0};
    const double f {rough.pressure_loss(thin, 1000.0 * rough.area() * speed) /
      (40.0 / 0.25 * 0.5 * 1000.0 * speed * speed)};
    EXPECT_NEAR(
      1.0 / std::sqrt(f), -2.0 * std::log10(height / (3.7 * 0.25)), 0.02);
  }
  // Between the regimes only the expression itself, (5.2), as it is printed.
  for (const double reynolds : {1500.0, 2100.0, 2400.0, 3000.0, 6000.0})
  {
    const double a {std::pow(-2.457 * std::log(
      std::pow(7.0 / reynolds, 0.9) + 0.27 * 1.0e-3), 16.0)};
    const double b {std::pow(37530.0 / reynolds, 16.0)};
    EXPECT_RELATIVE(
      darcy_friction_factor(reynolds, 1.0e-3),
      8.0 * std::pow(
        std::pow(8.0 / reynolds, 12.0) + std::pow(a + b, -1.5), 1.0 / 12.0),
      1.0e-13);
  }
  // A fitting takes its share of the dynamic pressure.
  const FeedLine<double> bare {0.25, 40.0, 1.0e-4, 0.0, 0.0};
  const FeedLine<double> fitted {0.25, 40.0, 1.0e-4, 2.5, 0.0};
  const double flow {1000.0 * bare.area() * 5.0};
  EXPECT_RELATIVE(
    fitted.pressure_loss(thin, flow) - bare.pressure_loss(thin, flow),
    2.5 * 0.5 * 1000.0 * 25.0,
    1.0e-11);
  // The two branches meet at Re = 1.
  EXPECT_RELATIVE(
    darcy_friction_factor(1.0, 0.01),
    darcy_friction_factor(std::nextafter(1.0, 0.0), 0.01),
    1.0e-14);
  EXPECT_THROW(darcy_friction_factor(0.0, 0.0), Error::InvalidArgument);
  EXPECT_THROW(darcy_friction_factor(1.0e5, -1.0), Error::InvalidArgument);
  EXPECT_THROW(darcy_friction_factor(1.0e5, 1.0), Error::InvalidArgument);
  EXPECT_THROW(darcy_friction_factor(nan_value, 0.0), Error::InvalidArgument);
}

/// The principle of equivalence: a column whose liquid accelerates as fast as
/// the vehicle's engines push weighs nothing in the pipe.
TEST(FeedSystemTests, AccelerationOfVehicleAndLiquidAreOne)
{
  const LineLiquid<double> liquid {1140.0, 1.9e-4, 1.0e5};
  const FeedLine<double> pipe {0.5, 12.0, 0.0, 0.0, 12.0};
  const double push {17.0};
  const double growth {liquid.density() * pipe.area() * push};
  const PumpInletCondition<double> falling {
    pipe.pump_inlet(liquid, 3.0e5, {0.0, push, 0.0, growth})};
  EXPECT_RELATIVE(falling.total_pressure, 3.0e5, 1.0e-12);
  // Gravity on the pad and thrust in space cannot be told apart, and a meter
  // of liquid in the tank is as good as a meter of line.
  const double rho_a {liquid.density() * push};
  EXPECT_RELATIVE(
    pipe.pump_inlet(liquid, 3.0e5, {4.0, push, 0.0, 0.0}).total_pressure,
    3.0e5 + rho_a * 16.0,
    1.0e-14);
}

/// Bernoulli's trumpet: a line without losses gives the flow all of its total
/// pressure back when it is brought to rest.
TEST(FeedSystemTests, SuctionHeadIsWhatIsLeftAboveBoiling)
{
  const FeedLine<double> pipe {0.4, 15.0, 1.0e-5, 1.5, 14.0};
  const LineLiquid<double> liquid {
    LineLiquid<double>::of(liquid_oxygen(), 90.0, 4.0e5)};
  const double g0 {9.80665};
  // Liquid that boils at the pressure of its tank has the head of its column
  // times a / g0, less the losses.
  const double boiling {liquid.vapor_pressure()};
  for (const double acceleration : {g0, 3.0 * g0})
  {
    const PumpInletCondition<double> still {
      pipe.pump_inlet(liquid, boiling, {6.0, acceleration, 0.0, 0.0})};
    EXPECT_RELATIVE(
      still.net_positive_suction_head, 20.0 * acceleration / g0, 1.0e-12);
  }
  const LineFlow<double> flow {6.0, 12.0, 800.0, 50.0};
  const PumpInletCondition<double> inlet {
    pipe.pump_inlet(liquid, 4.0e5, flow)};
  EXPECT_RELATIVE(
    inlet.velocity * liquid.density() * pi * 0.04, 800.0, 1.0e-14);
  EXPECT_RELATIVE(
    inlet.total_pressure - inlet.static_pressure,
    0.5 * liquid.density() * inlet.velocity * inlet.velocity,
    1.0e-11);
  EXPECT_RELATIVE(
    pipe.required_ullage_pressure(liquid, inlet.total_pressure, flow),
    4.0e5,
    1.0e-14);
  // In free fall the pump sees the tank less the losses.
  const PumpInletCondition<double> coasting {
    pipe.pump_inlet(liquid, 4.0e5, {6.0, 0.0, 800.0, 0.0})};
  EXPECT_RELATIVE(
    4.0e5 - coasting.total_pressure,
    pipe.pressure_loss(liquid, 800.0),
    1.0e-12);

  EXPECT_THROW((FeedLine<double> {0.4, 1.0, 0.0, 0.0, 1.1}),
    Error::InvalidArgument);
  EXPECT_THROW((FeedLine<double> {0.4, 1.0, 0.4, 0.0, 1.0}),
    Error::InvalidArgument);
  EXPECT_THROW((FeedLine<double> {0.4, 1.0, 0.0, -1.0, 1.0}),
    Error::InvalidArgument);
  EXPECT_THROW((LineLiquid<double> {1140.0, 0.0, 0.0}),
    Error::InvalidArgument);
  EXPECT_THROW(pipe.pump_inlet(liquid, 4.0e5, {-1.0, 1.0, 1.0, 0.0}),
    Error::InvalidArgument);
  EXPECT_THROW(pipe.pump_inlet(liquid, 4.0e5, {1.0, 1.0, nan_value, 0.0}),
    Error::InvalidArgument);
}

//------------------------------------------------------------------------------
// Waves in the line
//------------------------------------------------------------------------------

/// The pipe stores energy as its liquid does. For a pressure p a slice of unit
/// length holds p^2 A / (2 rho c^2) in the liquid and, in a wall of thickness
/// e, the hoop stress energy sigma^2 / (2 E) times pi D e, with the axial
/// stress nu sigma if the pipe is held. The wave speed is that of a liquid with
/// the energy of both.
TEST(FeedSystemTests, WaveSpeedCountsTheEnergyInTheWall)
{
  const double c {1000.0};
  const double rho {1140.0};
  const double d {0.6};
  const double e {3.0e-3};
  const double modulus {2.0e11};
  const double area {pi * d * d / 4.0};
  using Restraint = PipeRestraint<double>;
  for (const double nu : {0.0, 0.3, 0.5})
  {
    const double p {1.0e5};
    const double hoop {p * d / (2.0 * e)};
    const double axial {nu * hoop};
    const double wall {(hoop * hoop + axial * axial - 2.0 * nu * hoop * axial) /
      (2.0 * modulus) * pi * d * e};
    const double liquid {p * p * area / (2.0 * rho * c * c)};
    const double expected {c * std::sqrt(liquid / (liquid + wall))};
    const PipeWall<double> held {e, modulus, Restraint::Anchored {nu}};
    EXPECT_RELATIVE(held.wave_speed(c, rho, d), expected, 1.0e-13);
  }
  const PipeWall<double> free {e, modulus, Restraint::ExpansionJoints {}};
  const PipeWall<double> straight {e, modulus, Restraint::Anchored {0.0}};
  EXPECT_EQ(free.wave_speed(c, rho, d), straight.wave_speed(c, rho, d));
  EXPECT_THROW((PipeWall<double> {e, modulus, Restraint::Anchored {0.6}}),
    Error::InvalidArgument);
  EXPECT_THROW((PipeWall<double> {0.0, modulus,
    Restraint::ExpansionJoints {}}), Error::InvalidArgument);
}

const FeedLine<double> smooth_pipe {0.5, 20.0, 0.0, 0.0, 0.0};
/// Without a viscosity that matters.
const LineLiquid<double> thin_liquid {1140.0, 1.0e-30, 0.0};

/// A valve that shuts at once. In a frictionless line every wave comes back:
/// the sum of (p - p_0)^2 + Z^2 w^2 over the waves does not change, the surge
/// is that of Joukowsky, and after four travel times all is as it was.
TEST(FeedSystemTests, WavesInASmoothLineReturn)
{
  using Outlet = LineOutlet<double>;
  const std::size_t n {16};
  // Friction would still act through the wall law, so the flow is made slow.
  const double flow {1.0e-3};
  const double inlet {5.0e5};
  LineTransient<double> line {LineTransient<double>::steady(
    smooth_pipe, thin_liquid, 1000.0, n, inlet, 0.0, flow)};
  EXPECT_RELATIVE(line.time_step(), 20.0 / 1000.0 / 16.0, 1.0e-15);
  const double z {line.line().impedance()};
  EXPECT_RELATIVE(z, 1000.0 / smooth_pipe.area(), 1.0e-15);
  const double rise {line.line().sudden_closure_pressure_rise(flow)};
  EXPECT_RELATIVE(
    rise,
    1140.0 * 1000.0 * flow / (1140.0 * smooth_pipe.area()),
    1.0e-14);
  const auto energy = [&]()
  {
    double sum {0.0};
    for (std::size_t i {0}; i < n; ++i)
    {
      const double down {line.pressure()[i] - inlet + z * line.mass_flow()[i]};
      const double up {
        line.pressure()[i + 1] - inlet - z * line.mass_flow()[i + 1]};
      sum += down * down + up * up;
    }
    return sum;
  };
  line.step(inlet, 0.0, Outlet::MassFlow {0.0});
  EXPECT_NEAR(line.pressure()[n] - inlet, rise, 1.0e-6 * rise);
  const double first {energy()};
  for (std::size_t k {2}; k <= 4 * n; ++k)
  {
    line.step(inlet, 0.0, Outlet::MassFlow {0.0});
    const double at_valve {line.pressure()[n] - inlet};
    // Up for two travel times, down for two.
    EXPECT_NEAR(at_valve, k <= 2 * n ? rise : -rise, 1.0e-6 * rise) << k;
    EXPECT_NEAR(energy(), first, 1.0e-6 * first);
  }
  // One step later the first wave starts again.
  line.step(inlet, 0.0, Outlet::MassFlow {0.0});
  EXPECT_NEAR(line.pressure()[n] - inlet, rise, 1.0e-6 * rise);
}

/// The surge of a valve that takes the flow away evenly, from the simulated
/// line instead of the formula.
TEST(FeedSystemTests, SlowClosureSurges)
{
  using Outlet = LineOutlet<double>;
  const std::size_t n {20};
  const double flow {1.0e-3};
  const LiquidLine<double> waves {20.0, smooth_pipe.area(), 1140.0, 1000.0};
  for (const double periods : {0.7, 1.0, 1.6, 3.0, 5.5})
  {
    LineTransient<double> line {LineTransient<double>::steady(
      smooth_pipe, thin_liquid, 1000.0, n, 5.0e5, 0.0, flow)};
    const double closing {2.0 * waves.travel_time() * periods};
    double highest {0.0};
    for (int k {1}; k <= 600; ++k)
    {
      const double left {
        std::max(0.0, 1.0 - k * line.time_step() / closing)};
      line.step(5.0e5, 0.0, Outlet::MassFlow {flow * left});
      highest = std::max(highest, line.pressure()[n] - 5.0e5);
    }
    EXPECT_RELATIVE(
      waves.linear_closure_pressure_rise(flow, closing),
      highest,
      1.0e-5) << periods;
  }
  EXPECT_THROW(waves.linear_closure_pressure_rise(flow, -1.0),
    Error::InvalidArgument);
}

/// Whatever the start, the flow through an orifice ends where friction, column
/// and orifice share the pressure. The balance is that of the slow line.
TEST(FeedSystemTests, TransientEndsInTheSteadyFlowOfTheFeedLine)
{
  using Outlet = LineOutlet<double>;
  const FeedLine<double> pipe {0.2, 10.0, 1.0e-4, 6.0, 8.0};
  const LineLiquid<double> liquid {1140.0, 1.9e-4, 1.0e5};
  const Outlet::Orifice orifice {4.0e-4, 1.0e5};
  LineTransient<double> line {LineTransient<double>::steady(
    pipe, liquid, 900.0, 10, 4.0e5, 15.0, 10.0)};
  // The steady line begins and ends as the slow one does.
  EXPECT_EQ(line.pressure().front(), 4.0e5);
  EXPECT_RELATIVE(
    line.pressure().back(),
    pipe.pump_inlet(liquid, 4.0e5, {0.0, 15.0, 10.0, 0.0}).total_pressure,
    1.0e-14);
  for (int k {0}; k < 6000; ++k)
  {
    line.step(4.0e5, 15.0, orifice);
  }
  const double flow {line.mass_flow().back()};
  for (const double other : line.mass_flow())
  {
    EXPECT_RELATIVE(other, flow, 1.0e-10);
  }
  const double end {pipe.pump_inlet(
    liquid, 4.0e5, {0.0, 15.0, flow, 0.0}).total_pressure};
  EXPECT_RELATIVE(line.pressure().back(), end, 1.0e-10);
  EXPECT_RELATIVE(
    flow, 4.0e-4 * std::sqrt(2.0 * 1140.0 * (end - 1.0e5)), 1.0e-9);
  // From the outside in: the orifice drives liquid back.
  LineTransient<double> back {LineTransient<double>::steady(
    pipe, liquid, 900.0, 10, 4.0e5, 15.0, 0.0)};
  back.step(4.0e5, 15.0, Outlet::Orifice {4.0e-3, 3.0e6});
  EXPECT_LT(back.mass_flow().back(), 0.0);
  EXPECT_RELATIVE(
    back.mass_flow().back(),
    -4.0e-3 * std::sqrt(2.0 * 1140.0 * (3.0e6 - back.pressure().back())),
    1.0e-9);
}

TEST(FeedSystemTests, ColumnThatTearsLeavesTheLineAsItWas)
{
  using Outlet = LineOutlet<double>;
  const LineLiquid<double> liquid {1140.0, 1.9e-4, 1.0e5};
  LineTransient<double> line {LineTransient<double>::steady(
    smooth_pipe, liquid, 1000.0, 8, 1.2e5, 0.0, 0.0)};
  const std::vector<double> before {line.pressure()};
  try
  {
    // A pump that starts to draw at once pulls the pressure down.
    line.step(1.2e5, 0.0, Outlet::MassFlow {500.0});
    ADD_FAILURE();
  }
  catch (const Error::ColumnSeparation& error)
  {
    EXPECT_EQ(error.point, 8U);
    EXPECT_LT(error.pressure, 1.0e5);
  }
  EXPECT_EQ(line.pressure(), before);
  EXPECT_THROW(line.step(9.0e4, 0.0, Outlet::MassFlow {0.0}),
    Error::ColumnSeparation);
  EXPECT_THROW(line.step(nan_value, 0.0, Outlet::MassFlow {0.0}),
    Error::ColumnSeparation);
  EXPECT_THROW(line.step(1.2e5, nan_value, Outlet::MassFlow {0.0}),
    Error::ColumnSeparation);
  EXPECT_THROW(line.step(1.2e5, 0.0, Outlet::MassFlow {nan_value}),
    Error::ColumnSeparation);
  EXPECT_THROW(line.step(1.2e5, 0.0, Outlet::Orifice {-1.0, 1.0e5}),
    Error::InvalidArgument);
  EXPECT_NO_THROW(line.step(1.2e5, 0.0, Outlet::Orifice {0.0, 1.0e5}));
  EXPECT_EQ(line.mass_flow().back(), 0.0);
  EXPECT_THROW(LineTransient<double>::steady(
    smooth_pipe, liquid, 1000.0, 0, 1.2e5, 0.0, 0.0), Error::InvalidArgument);
  EXPECT_THROW(LineTransient<double>::steady(
    smooth_pipe, liquid, 1000.0, 4, 0.9e5, 0.0, 0.0), Error::ColumnSeparation);
}

/// (7.6) by shooting: the standing wave is integrated from the tank down and
/// has to feed the compliance at the end. Mode n has n - 1 nodes of pressure
/// on the way.
TEST(FeedSystemTests, StandingWaveFeedsTheComplianceAtItsEnd)
{
  const LiquidLine<double> line {20.0, 0.2, 1140.0, 1000.0};
  for (const double share : {1.0e-3, 0.3, 1.0, 40.0, 1.0e6})
  {
    const double end {share * line.compliance()};
    for (const std::size_t mode : {1U, 2U, 3U, 7U})
    {
      const double omega {line.natural_frequency(mode, end)};
      // p' = -omega w / A, w' = omega A / a^2 p for the amplitudes of a wave
      // whose flow leads by a quarter.
      double p {0.0};
      double w {1.0};
      int nodes {0};
      const int pieces {4000};
      const double h {20.0 / pieces};
      const auto slope_p = [&](const double flow)
      {
        return omega * flow / 0.2;
      };
      const auto slope_w = [&](const double pressure)
      {
        return -omega * 0.2 / 1.0e6 * pressure;
      };
      for (int i {0}; i < pieces; ++i)
      {
        const double p1 {slope_p(w)};
        const double w1 {slope_w(p)};
        const double p2 {slope_p(w + 0.5 * h * w1)};
        const double w2 {slope_w(p + 0.5 * h * p1)};
        const double p3 {slope_p(w + 0.5 * h * w2)};
        const double w3 {slope_w(p + 0.5 * h * p2)};
        const double p4 {slope_p(w + h * w3)};
        const double w4 {slope_w(p + h * p3)};
        const double next {p + h / 6.0 * (p1 + 2.0 * p2 + 2.0 * p3 + p4)};
        nodes += i > 0 && (next > 0.0) != (p > 0.0) ? 1 : 0;
        p = next;
        w += h / 6.0 * (w1 + 2.0 * w2 + 2.0 * w3 + w4);
      }
      EXPECT_NEAR(w, omega * end * p, 1.0e-7 * (1.0 + share)) <<
        share << " " << mode;
      EXPECT_EQ(nodes, static_cast<int>(mode) - 1) << share << " " << mode;
    }
  }
  // A closed end, and a spring so soft that the column moves as one mass.
  EXPECT_RELATIVE(line.natural_frequency(1, 0.0), pi * 25.0, 1.0e-15);
  EXPECT_RELATIVE(
    line.natural_frequency(1, 1.0),
    1.0 / std::sqrt(line.inertance() * 1.0),
    1.0e-5);
  EXPECT_THROW(line.natural_frequency(0, 0.0), Error::InvalidArgument);
  EXPECT_THROW(line.natural_frequency(1, -1.0), Error::InvalidArgument);
}

//------------------------------------------------------------------------------
// Polynomials
//------------------------------------------------------------------------------

/// Polynomials made from roots that are known.
TEST(FeedSystemTests, RootsInTheRightHalfPlaneAreCounted)
{
  Uniform random {};
  for (int i {0}; i < 400; ++i)
  {
    auto f = Polynomial<double>::constant(random.between(0.1, 10.0));
    std::size_t expected {0};
    const int factors {1 + i % 9};
    for (int k {0}; k < factors; ++k)
    {
      const double size {std::pow(10.0, random.between(-2.0, 2.0))};
      const double sign {random.between(0.0, 1.0) < 0.5 ? -1.0 : 1.0};
      if (random.between(0.0, 1.0) < 0.3)
      {
        f = f.times(Polynomial<double> {{-sign * size, 1.0}});
        expected += sign > 0.0 ? 1 : 0;
      }
      else
      {
        const double damping {std::pow(10.0, random.between(-3.0, -0.1))};
        f = f.times(Polynomial<double> {
          {size * size, -sign * 2.0 * damping * size, 1.0}});
        expected += sign > 0.0 ? 2 : 0;
      }
    }
    EXPECT_EQ(f.right_half_plane_roots(), expected) << i;
    // The mirror image has the others.
    std::vector<double> mirrored {f.coefficients()};
    for (std::size_t k {1}; k < mirrored.size(); k += 2)
    {
      mirrored[k] = -mirrored[k];
    }
    EXPECT_EQ(
      Polynomial<double> {mirrored}.right_half_plane_roots(),
      *f.degree() - expected);
  }
  using Poly = Polynomial<double>;
  EXPECT_EQ(Poly::constant(5.0).right_half_plane_roots(), 0U);
  EXPECT_FALSE((Poly {{1.0, 0.0, 1.0}}).right_half_plane_roots());
  EXPECT_FALSE((Poly {{0.0, 1.0}}).right_half_plane_roots());
  EXPECT_FALSE(Poly::zero().right_half_plane_roots());
  EXPECT_FALSE((Poly {{1.0, nan_value, 1.0}}).right_half_plane_roots());
  EXPECT_EQ((Polynomial<float> {{1.0f, -0.01f, 1.0f}})
    .right_half_plane_roots(), 2U);
}

TEST(FeedSystemTests, PolynomialsFormARing)
{
  using Poly = Polynomial<double>;
  const Poly f {{1.0, -2.0, 0.0, 3.0}};
  const Poly g {{4.0, 5.0}};
  const Complex s {0.3, -1.7};
  EXPECT_LT(std::abs(
    f.times(g).evaluate(s) - f.evaluate(s) * g.evaluate(s)), 1.0e-13);
  EXPECT_LT(std::abs(
    f.minus(g).evaluate(s) - (f.evaluate(s) - g.evaluate(s))), 1.0e-14);
  EXPECT_LT(std::abs(
    f.derivative().evaluate(s) - (-2.0 + 9.0 * s * s)), 1.0e-13);
  EXPECT_RELATIVE(f.magnitude(2.0), 1.0 + 4.0 + 24.0, 1.0e-15);
  EXPECT_FALSE(f.minus(f).degree());
  EXPECT_EQ(Poly({1.0, 0.0, 0.0}).degree(), 0U);
}

//------------------------------------------------------------------------------
// Pogo
//------------------------------------------------------------------------------

struct Case
{
  StructuralMode<double> mode;
  OscillatingLine<double> line;
  CavitationDynamics<double> inlet;
  std::optional<Accumulator<double>> accumulator;
  EngineResponse<double> engine;

  PogoLoop<double> loop() const
  {
    return PogoLoop<double> {mode, line, inlet, accumulator, engine};
  }
};

Case invented_case()
{
  return Case {
    {60.0, 0.01, 1.5e5, 1.1, 0.8, 0.9, 1140.0 * 12.0 * 1.1},
    {LiquidLine<double> {20.0, 0.2, 1140.0, 1000.0}, 50.0, 3},
    {1.0e-6, 2.0e-4},
    std::nullopt,
    {1.3, 5.0e3, 40.0, 4.0e3, 2.0e-3, 2.4}};
}

Case random_case(Uniform& random, const bool with_accumulator)
{
  Case c {
    {random.between(20.0, 120.0), random.between(0.002, 0.05),
      random.between(1.5e5, 6.0e5), random.between(-1.5, 1.5),
      random.between(-1.5, 1.5), random.between(-1.5, 1.5),
      random.between(-2.0e4, 2.0e4)},
    {LiquidLine<double> {random.between(5.0, 30.0), random.between(0.1, 0.4),
        random.between(420.0, 1200.0), random.between(600.0, 1300.0)},
      random.between(0.0, 200.0),
      static_cast<std::size_t>(random.between(0.0, 4.0))},
    {std::pow(10.0, random.between(-7.0, -5.0)), 0.0},
    std::nullopt,
    {random.between(1.0, 2.0), random.between(2.0e3, 1.0e4),
      random.between(0.0, 80.0), random.between(1.0e3, 1.0e4),
      random.between(0.0, 4.0e-3), random.between(0.2, 3.0)}};
  if (with_accumulator)
  {
    c.accumulator = Accumulator<double> {
      std::pow(10.0, random.between(-6.0, -4.0)),
      random.between(0.0, 20.0),
      random.between(0.0, 500.0)};
  }
  return c;
}

/// The amplitudes of a vibration q = 1 of the structure with a complex
/// frequency, walked down from the tank with numbers instead of polynomials.
/// The liquid that leaves the tank is the unknown; the pump settles it.
struct Vibration
{
  Complex tank_flow; ///< Relative to the tank.
  Complex tank_pressure;
  Complex inlet_flow; ///< Relative to the pump, all of it.
  Complex end_pressure; ///< Of the line.
  Complex pump_pressure;
  Complex pump_flow; ///< Through the pump.
  Complex neck_flow;
  Complex thrust;
};

Vibration vibration_of(const Case& c, const Complex s)
{
  const double area {c.line.line.area()};
  const double mass_per_length {c.line.line.density() * area};
  const std::size_t n {c.line.segments};
  const double inertance {
    n == 0 ? c.line.line.inertance() : c.line.line.inertance() / (2.0 * n)};
  const double compliance {n == 0 ? 0.0 : c.line.line.compliance() / n};
  // What the pump side takes per pressure at the pump inlet.
  const Complex chamber {c.engine.chamber_pressure_per_flow /
    (1.0 + c.engine.chamber_time_constant * s)};
  const Complex through {c.engine.pump_gain /
    (c.engine.resistance + c.engine.discharge_inertance * s + chamber)};
  const Complex into_pump {(through + c.inlet.compliance * s) /
    (1.0 - c.inlet.mass_flow_gain_factor * s)};
  const Complex into_neck {c.accumulator ?
    1.0 / (c.accumulator->resistance + c.accumulator->inertance * s +
      1.0 / (c.accumulator->compliance * s)) :
    0.0};
  const Complex admittance {into_pump + into_neck};

  Vibration v {};
  v.tank_pressure = c.mode.tank_pressure_gain * s * s;
  // The end is linear in the outflow and in the motion q of the structure.
  const auto walk = [&](const Complex outflow, const double q)
  {
    Complex p {q * v.tank_pressure};
    Complex w {
      outflow - q * mass_per_length * c.mode.tank_outlet_displacement * s};
    p -= inertance * s * w;
    for (std::size_t i {0}; i < n; ++i)
    {
      w -= compliance * s * p;
      p -= inertance * s * w;
      if (i + 1 < n)
      {
        p -= inertance * s * w;
      }
    }
    const Complex relative {
      w + q * mass_per_length * c.mode.pump_displacement * s};
    // The pressure behind the resistance of the line, and what is left over
    // of the flow that the pump side takes there.
    const Complex inlet {p - c.line.resistance * relative};
    return std::array<Complex, 4> {
      relative - admittance * inlet, relative, p, inlet};
  };
  v.tank_flow = -walk(0.0, 1.0)[0] / walk(1.0, 0.0)[0];
  const std::array<Complex, 4> end {walk(v.tank_flow, 1.0)};
  v.inlet_flow = end[1];
  v.end_pressure = end[2];
  v.pump_pressure = end[3];
  v.pump_flow = through * v.pump_pressure;
  v.neck_flow = into_neck * v.pump_pressure;
  v.thrust = c.engine.thrust_per_chamber_pressure * chamber * v.pump_flow;
  return v;
}

/// The mean over a period of a product of two oscillations.
double mean_product(const Complex a, const Complex b)
{
  return 0.5 * (a * std::conj(b)).real();
}

/// At the boundary of stability no energy is left over in a period. The power
/// of the thrust on the structure is what the structure's damping, the
/// resistance of the line, the neck of the accumulator and the pump take. The
/// pump gets p w / rho of the flow that enters it with the pressure at its
/// inlet. The forces of the liquid on the structure do not appear: they are
/// inside. So this sees a wrong sign in any of them.
TEST(FeedSystemTests, NeutralVibrationHasABalancedEnergy)
{
  Uniform random {};
  int solved {0};
  for (int i {0}; i < 60; ++i)
  {
    Case c {random_case(random, i % 2 == 1)};
    NeutralDamping<double> neutral {};
    try
    {
      neutral = c.loop().neutral_damping();
    }
    catch (const Error::InvalidArgument&)
    {
      // The liquid would take over more than the modal mass.
      continue;
    }
    ++solved;
    const Complex s {0.0, neutral.angular_frequency};
    const Vibration v {vibration_of(c, s)};
    const double density {c.line.line.density()};
    const Complex velocity {s};
    const double thrust {mean_product(
      v.thrust, c.mode.thrust_displacement * velocity)};
    const double damping {2.0 * neutral.damping_ratio *
      c.mode.angular_frequency * c.mode.modal_mass *
      mean_product(velocity, velocity)};
    const double line {c.line.resistance *
      mean_product(v.inlet_flow, v.inlet_flow) / density};
    // Into cavities, pump and accumulator together.
    const double end {mean_product(v.pump_pressure, v.inlet_flow) / density};
    const double size {
      std::abs(thrust) + std::abs(damping) + line + std::abs(end)};
    EXPECT_NEAR(thrust, damping + line + end, 1.0e-9 * size) << i;
    // The neck takes its share, the gas in the accumulator gives it all back.
    if (c.accumulator)
    {
      EXPECT_NEAR(
        mean_product(v.pump_pressure, v.neck_flow),
        c.accumulator->resistance * mean_product(v.neck_flow, v.neck_flow),
        1.0e-9 * std::abs(v.pump_pressure) * std::abs(v.neck_flow));
    }
  }
  EXPECT_GT(solved, 40);
}

/// The root that is reported moves the structure by its own forces, (8.4), with
/// the amplitudes of the walk.
TEST(FeedSystemTests, StructuralRootMovesTheStructure)
{
  Uniform random {};
  int solved {0};
  for (int i {0}; i < 60; ++i)
  {
    Case c {random_case(random, i % 2 == 1)};
    c.inlet.mass_flow_gain_factor = i % 3 == 0 ? 1.0e-5 : 0.0;
    ClosedLoopMode<double> root {};
    try
    {
      root = c.loop().structural_root();
    }
    catch (const Error::InvalidArgument&)
    {
      continue;
    }
    ++solved;
    const Complex s {root.growth_rate, root.angular_frequency};
    const Vibration v {vibration_of(c, s)};
    const double omega {c.mode.angular_frequency};
    const double area {c.line.line.area()};
    const Complex structure {c.mode.modal_mass *
      (s * s + 2.0 * c.mode.damping_ratio * omega * s + omega * omega)};
    const Complex force {c.mode.thrust_displacement * v.thrust +
      c.mode.tank_pressure_gain / c.line.line.density() * s * v.tank_flow +
      area * (c.mode.tank_outlet_displacement * v.tank_pressure -
        c.mode.pump_displacement * v.end_pressure)};
    EXPECT_LT(
      std::abs(structure - force),
      1.0e-8 * c.mode.modal_mass * omega * omega) << i;
    EXPECT_RELATIVE(root.damping_ratio(), -s.real() / std::abs(s), 1.0e-14);
  }
  EXPECT_GT(solved, 40);
}

/// What the choice of the generalized displacement, of the unit of time or of
/// the direction that is called forward may not change.
TEST(FeedSystemTests, PogoDoesNotDependOnTheScaleOfTheMode)
{
  Case c {invented_case()};
  c.accumulator = Accumulator<double> {3.0e-5, 5.0, 300.0};
  const double needed {c.loop().neutral_damping().damping_ratio};
  const ClosedLoopMode<double> root {c.loop().structural_root()};
  for (const double scale : {1.0e-3, -1.0, 50.0})
  {
    Case other {c};
    other.mode.modal_mass *= scale * scale;
    other.mode.tank_outlet_displacement *= scale;
    other.mode.pump_displacement *= scale;
    other.mode.thrust_displacement *= scale;
    other.mode.tank_pressure_gain *= scale;
    EXPECT_RELATIVE(
      other.loop().neutral_damping().damping_ratio, needed, 1.0e-9);
    EXPECT_NEAR(
      other.loop().structural_root().growth_rate, root.growth_rate, 1.0e-9);
  }
}

/// A gas volume without a neck is one more compliance at the pump, and one
/// behind a neck through which nothing moves is none.
TEST(FeedSystemTests, AccumulatorInItsLimits)
{
  Case c {invented_case()};
  c.inlet.mass_flow_gain_factor = 0.0;
  Case beside {c};
  beside.accumulator = Accumulator<double> {4.0e-6, 0.0, 0.0};
  Case softer {c};
  softer.inlet.compliance += 4.0e-6;
  EXPECT_RELATIVE(
    beside.loop().neutral_damping().damping_ratio,
    softer.loop().neutral_damping().damping_ratio,
    1.0e-10);
  Case stuck {c};
  stuck.accumulator = Accumulator<double> {4.0e-6, 0.0, 1.0e12};
  EXPECT_RELATIVE(
    stuck.loop().neutral_damping().damping_ratio,
    c.loop().neutral_damping().damping_ratio,
    1.0e-6);
  // 0.02 m^3 of gas at 4 bar: d(rho V) / dp = rho V / (n p).
  const Accumulator<double> gas {
    Accumulator<double>::of_gas(0.02, 4.0e5, 1.4, 1140.0, 5.0, 300.0)};
  const double slope {(0.02 * std::pow(4.0e5 / 4.001e5, 1.0 / 1.4) -
    0.02 * std::pow(4.0e5 / 3.999e5, 1.0 / 1.4)) / 200.0};
  EXPECT_RELATIVE(gas.compliance, -1140.0 * slope, 1.0e-6);
  EXPECT_EQ(gas.inertance, 5.0);
  EXPECT_EQ(gas.resistance, 300.0);
  EXPECT_THROW(Accumulator<double>::of_gas(0.02, 0.0, 1.4, 1140.0, 5.0, 1.0),
    Error::InvalidArgument);
}

/// More thrust and less damping are two roads to one boundary. A thrust that
/// is absurdly large can open a second range of dampings that are unstable,
/// above the first. The neutral damping is then the upper end of the upper
/// range.
TEST(FeedSystemTests, CriticalThrustAndNeutralDampingMeet)
{
  Uniform random {};
  int found {0};
  for (int i {0}; i < 40; ++i)
  {
    Case c {random_case(random, i % 2 == 1)};
    try
    {
      const std::optional<double> factor {c.loop().critical_thrust_factor()};
      if (!factor || c.loop().unstable_root_count() != std::size_t {0})
      {
        continue;
      }
      ++found;
      c.engine.thrust_per_chamber_pressure *= *factor;
      const double neutral {c.loop().neutral_damping().damping_ratio};
      EXPECT_GE(neutral, c.mode.damping_ratio * (1.0 - 1.0e-7)) << i;
      if (*factor < 100.0)
      {
        EXPECT_RELATIVE(neutral, c.mode.damping_ratio, 1.0e-7) << i;
        EXPECT_NEAR(c.loop().damping_gain_margin(), 0.0, 1.0e-6) << i;
      }
      for (const double share : {0.999, 1.001})
      {
        Case near_by {c};
        near_by.engine.thrust_per_chamber_pressure *= share;
        EXPECT_EQ(
          near_by.loop().unstable_root_count(),
          share < 1.0 ? 0U : 2U) << i;
      }
    }
    catch (const Error::InvalidArgument&)
    {
      continue;
    }
  }
  EXPECT_GT(found, 8);
}

/// NASA SP-8055 Eq. A-3 for a heavy structure at the frequency of the line,
/// (8.12), and the factor that decides whether pogo is possible at all: when
/// the pressure at the end of the line nullifies the thrust, the engines damp.
TEST(FeedSystemTests, OpposingPressureCanOutweighTheThrust)
{
  Case c {invented_case()};
  const LiquidLine<double>& pipe {c.line.line};
  const double depth {12.0};
  c.line.segments = 0;
  c.line.resistance = 0.0;
  c.inlet.mass_flow_gain_factor = 0.0;
  c.engine.pump_gain = 1.0;
  c.engine.discharge_inertance = 0.0;
  c.engine.chamber_time_constant = 0.0;
  c.mode = {
    1.0 / std::sqrt(pipe.inertance() * c.inlet.compliance),
    0.001, 1.0e11, 1.0, 1.0, 1.0, pipe.density() * depth};
  const double column {depth + pipe.length()};
  const double resistance {
    c.engine.resistance + c.engine.chamber_pressure_per_flow};
  for (const double share : {0.4, 0.9, 1.1, 2.7})
  {
    // Theta such that D of (8.12) is this share.
    c.engine.thrust_per_chamber_pressure = column / pipe.length() *
      pipe.area() * resistance /
      (share * c.engine.chamber_pressure_per_flow);
    const double thrust_per_flow {c.engine.thrust_per_chamber_pressure *
      c.engine.chamber_pressure_per_flow};
    const double gain {
      pipe.density() * column * thrust_per_flow / pipe.inertance()};
    const double needed {c.loop().neutral_damping().damping_ratio};
    EXPECT_RELATIVE(
      needed,
      gain * (1.0 - share) /
        (2.0 * c.mode.angular_frequency * c.mode.modal_mass),
      2.0e-3) << share;
    EXPECT_EQ(std::isinf(c.loop().damping_gain_margin()), share > 1.0);
  }
}

TEST(FeedSystemTests, UncoupledModeNeedsNoDamping)
{
  Case c {invented_case()};
  c.mode.tank_outlet_displacement = 0.0;
  c.mode.pump_displacement = 0.0;
  c.mode.tank_pressure_gain = 0.0;
  const NeutralDamping<double> neutral {c.loop().neutral_damping()};
  EXPECT_NEAR(neutral.damping_ratio, 0.0, 1.0e-15);
  EXPECT_RELATIVE(neutral.angular_frequency, 60.0, 1.0e-14);
  const ClosedLoopMode<double> root {c.loop().structural_root()};
  EXPECT_RELATIVE(root.growth_rate, -0.6, 1.0e-12);
  EXPECT_RELATIVE(
    root.angular_frequency, 60.0 * std::sqrt(1.0 - 1.0e-4), 1.0e-14);
  EXPECT_FALSE(c.loop().critical_thrust_factor());
}

/// SP-8055 Eq. 2: twice the damping that is needed is 6 decibels. An engine
/// that pushes the other way has a boundary of its own, not minus the first.
TEST(FeedSystemTests, MarginsAreThoseOfTheVehicle)
{
  Case c {invented_case()};
  c.accumulator = Accumulator<double> {3.0e-5, 5.0, 300.0};
  c.mode.damping_ratio = 2.0 * c.loop().neutral_damping().damping_ratio;
  EXPECT_NEAR(c.loop().damping_gain_margin(), 6.020599913279624, 1.0e-9);
  const std::optional<double> forward {c.loop().critical_thrust_factor()};
  ASSERT_TRUE(forward);
  EXPECT_GT(*forward, 1.0);
  c.mode.thrust_displacement = -c.mode.thrust_displacement;
  const std::optional<double> backward {c.loop().critical_thrust_factor()};
  ASSERT_TRUE(backward);
  EXPECT_GT(*backward, *forward);
  const double thrust {c.engine.thrust_per_chamber_pressure};
  c.engine.thrust_per_chamber_pressure = thrust * *backward * 0.999;
  EXPECT_EQ(c.loop().unstable_root_count(), 0U);
  c.engine.thrust_per_chamber_pressure = thrust * *backward * 1.001;
  EXPECT_EQ(c.loop().unstable_root_count(), 2U);
}

/// The least modal mass is where the highest coefficient of the characteristic
/// polynomial, which is linear in the mass, changes its sign.
TEST(FeedSystemTests, ModalMassMustCarryTheLiquid)
{
  for (const std::size_t segments : {0U, 1U, 4U})
  {
    Case c {invented_case()};
    c.line.segments = segments;
    const auto leading = [&c](const double mass)
    {
      c.mode.modal_mass = mass;
      const auto p = c.loop().characteristic_polynomial();
      // Per unit of the mass term: s^2 alone has the coefficient M w^2.
      return p.coefficients()[*p.degree()];
    };
    const double at_one {leading(4.0e5)};
    const double at_two {leading(8.0e5)};
    const double least {
      4.0e5 - at_one * 4.0e5 / (at_two - at_one)};
    c.mode.modal_mass = 1.0001 * least;
    EXPECT_NO_THROW(c.loop()) << segments;
    c.mode.modal_mass = 0.9999 * least;
    EXPECT_THROW(c.loop(), Error::InvalidArgument) << segments;
  }
}

/// The whole module in single precision.
TEST(FeedSystemTests, SinglePrecisionGivesTheSameAnswers)
{
  const Case c {invented_case()};
  const auto real = [](const double value)
  {
    return static_cast<float>(value);
  };
  const LiquidLine<float> line {20.0f, 0.2f, 1140.0f, 1000.0f};
  const PogoLoop<float> loop {
    StructuralMode<float> {60.0f, 0.01f, 1.5e5f, 1.1f, 0.8f, 0.9f,
      real(c.mode.tank_pressure_gain)},
    OscillatingLine<float> {line, 50.0f, 3},
    CavitationDynamics<float> {1.0e-6f, 2.0e-4f},
    std::nullopt,
    EngineResponse<float> {1.3f, 5.0e3f, 40.0f, 4.0e3f, 2.0e-3f, 2.4f}};
  EXPECT_EQ(loop.unstable_root_count(), c.loop().unstable_root_count());
  EXPECT_NEAR(
    loop.structural_root().growth_rate,
    c.loop().structural_root().growth_rate,
    1.0e-3);
  EXPECT_RELATIVE(
    loop.neutral_damping().damping_ratio,
    c.loop().neutral_damping().damping_ratio,
    1.0e-4);
  EXPECT_RELATIVE(
    line.natural_frequency(2, 1.0e-6f),
    c.line.line.natural_frequency(2, 1.0e-6),
    1.0e-5);

  const auto collapse = [](const auto zero)
  {
    using Field = std::remove_const_t<decltype(zero)>;
    const auto number = [](const double value)
    {
      return static_cast<Field>(value);
    };
    const ReferenceFluid<Field> fluid {oxygen<Field>()};
    const FluidVapor<Field, ReferenceFluid<Field>> vapor {fluid};
    const CovolumeGas<Field> gas {CovolumeGas<Field>::helium()};
    const Field pressure {number(4.0e5)};
    using AnyTank = PressurizedTank<
      Field, CovolumeGas<Field>, FluidVapor<Field, ReferenceFluid<Field>>>;
    const AnyTank tank {
      TankShape<Field> {number(2.0), number(1.2), number(6.0), number(1.2)},
      StoredLiquid<Field>::of(fluid, number(90.0), pressure),
      UllageHeatTransfer<Field> {
        number(20.0), number(5.0), number(500.0), number(1.0e4)},
      gas,
      vapor};
    const Expulsion<
      Field, CovolumeGas<Field>, FluidVapor<Field, ReferenceFluid<Field>>>
      expulsion {
        tank,
        typename PressurantSupply<Field>::Autogenous {
          vapor.state_at_pressure(number(300.0), pressure).specific_enthalpy,
          Regulator<Field> {pressure, number(1.0), number(0.0)}}};
    return static_cast<double>(expulsion.drain(
      expulsion.start(
        tank.initial_state(number(9.0e4), number(150.0), pressure, pressure),
        std::nullopt),
      number(800.0),
      number(100.0),
      100).end.collapse_factor());
  };
  const double expected {collapse(0.0)};
  EXPECT_GT(expected, 1.0);
  EXPECT_RELATIVE(collapse(0.0f), expected, 1.0e-3);
}

TEST(FeedSystemTests, ImpossibleLoopsAreRefused)
{
  const auto refused = [](const auto& change)
  {
    Case c {invented_case()};
    c.accumulator = Accumulator<double> {3.0e-5, 5.0, 300.0};
    change(c);
    EXPECT_THROW(c.loop(), Error::InvalidArgument);
  };
  refused([](Case& c) { c.mode.angular_frequency = 0.0; });
  refused([](Case& c) { c.mode.damping_ratio = -0.1; });
  refused([](Case& c) { c.mode.modal_mass = 0.0; });
  refused([](Case& c) { c.mode.pump_displacement = nan_value; });
  refused([](Case& c) { c.line.resistance = -1.0; });
  refused([](Case& c) { c.inlet.compliance = infinity; });
  refused([](Case& c) { c.inlet.mass_flow_gain_factor = -1.0; });
  refused([](Case& c) { c.accumulator->compliance = 0.0; });
  refused([](Case& c) { c.accumulator->inertance = -1.0; });
  refused([](Case& c) { c.engine.resistance = 0.0; });
  refused([](Case& c) { c.engine.pump_gain = -1.0; });
  refused([](Case& c) { c.engine.chamber_time_constant = nan_value; });
  refused([](Case& c) { c.line.segments = 200; });
  Case surging {invented_case()};
  surging.inlet.mass_flow_gain_factor = 2.0e-2;
  EXPECT_THROW(surging.loop().neutral_damping(), Error::FeedSystemUnstable);
  EXPECT_THROW(
    surging.loop().critical_thrust_factor(), Error::FeedSystemUnstable);
  Case creeping {invented_case()};
  creeping.mode.damping_ratio = 1.0;
  EXPECT_NO_THROW(creeping.loop().neutral_damping());
  EXPECT_THROW(creeping.loop().structural_root(), Error::InvalidArgument);
}

} // namespace LiquidRocketEngineFeedSystem
} // namespace GoogleUnitTests
