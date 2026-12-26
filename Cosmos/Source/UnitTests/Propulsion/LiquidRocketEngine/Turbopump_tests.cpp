//------------------------------------------------------------------------------
/// \file Turbopump_tests.cpp
/// \brief Pumps, turbines and their shaft against the mechanics they stand for.
///
/// Derivation: documents/derivations/Turbopumps.md. The Rust twin is tested
/// with closed forms and tables. The questions here are others: where a column
/// of liquid comes to rest against a pump, what a blade does if it is a mirror
/// that moves, how long a shaft takes to run up, which geared machine equals
/// which direct one.
//------------------------------------------------------------------------------
#include "Numerical/ODE/StateVector.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Impeller.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Pump.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Rotor.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Similarity.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Suction.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Turbine.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/TurbineStage.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <gtest/gtest.h>
#include <initializer_list>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

using namespace Propulsion::LiquidRocketEngine::Turbopump;

using Numerical::ODE::runge_kutta_4_step_state;

namespace GoogleUnitTests
{
namespace LiquidRocketEngineTurbopump
{

constexpr double pi {std::numbers::pi};
constexpr double degree {pi / 180.0};
constexpr double g_0 {9.80665};
constexpr double nan_value {std::numeric_limits<double>::quiet_NaN()};
constexpr double infinity {std::numeric_limits<double>::infinity()};

#define EXPECT_RELATIVE(computed, expected, tolerance) \
  EXPECT_NEAR(computed, expected, (tolerance) * std::abs(expected))

/// Uniform numbers from a fixed seed, the same on every platform.
class RandomNumbers
{
  public:

    explicit RandomNumbers(const std::uint64_t seed):
      engine_{seed}
    {}

    double between(const double lower, const double upper)
    {
      return lower + (upper - lower) *
        std::ldexp(static_cast<double>(engine_() >> 11), -53);
    }

  private:

    std::mt19937_64 engine_;
};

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

/// One number that RK4 can advance.
struct Scalar
{
  double value;

  Scalar add_scaled(const double factor, const Scalar& direction) const
  {
    return Scalar{value + factor * direction.value};
  }
};

/// y(t_end) of y' = f(y) from y(0), with RK4. `after_step` may correct y.
double integrate(
  const std::function<double(double)>& f,
  const double initial,
  const double end_time,
  const int steps,
  const std::function<double(double)>& after_step =
    [](const double y) { return y; })
{
  const double step {end_time / steps};
  Scalar y {initial};
  for (int i {0}; i < steps; ++i)
  {
    y = runge_kutta_4_step_state(
      [&f](const double, const Scalar& state)
      {
        return Scalar{f(state.value)};
      },
      i * step,
      y,
      step);
    y.value = after_step(y.value);
  }
  return y.value;
}

//------------------------------------------------------------------------------
// Similarity
//------------------------------------------------------------------------------

/// A pure number does not change with the units of length and time. A quantity
/// in m^a s^b has the value x L^-a T^-b when L metres and T seconds are the
/// units; g_0 is fixed in the functions, so the head carries the change of
/// g_0 H.
TEST(TurbopumpSimilarityTests, PureNumbersDoNotChangeWithTheUnits)
{
  constexpr double speed {3298.0};
  constexpr double flow {0.0402};
  constexpr double head {5138.0};
  constexpr double tip_speed {296.0};
  for (const double length : {0.3048, 2.0, 1000.0})
  {
    for (const double time : {1.0 / 60.0, 1.0, 3.0})
    {
      const double new_speed {speed * time};
      const double new_flow {flow * time / (length * length * length)};
      const double new_head {head * time * time / (length * length)};
      EXPECT_RELATIVE(
        specific_speed(new_speed, new_flow, new_head),
        specific_speed(speed, flow, head),
        1.0e-14);
      EXPECT_RELATIVE(
        suction_specific_speed(new_speed, new_flow, new_head),
        specific_speed(speed, flow, head),
        1.0e-14);
      EXPECT_RELATIVE(
        head_coefficient(new_head, tip_speed * time / length),
        head_coefficient(head, tip_speed),
        1.0e-14);
    }
  }
}

/// The first fuel stage of the RL10A-3-3A (NASA TM-107318 Table 6.1.1, p. 37),
/// once in rpm, gallons of 231 cubic inches and feet, once in SI.
TEST(TurbopumpSimilarityTests, TheCustomaryNumberIsTheOneOfRpmGallonsAndFeet)
{
  constexpr double rpm {31494.0};
  constexpr double gallons {637.8};
  constexpr double feet {16858.0};
  constexpr double inch {0.0254};
  const double by_hand {rpm * std::sqrt(gallons) / std::pow(feet, 0.75)};
  EXPECT_RELATIVE(
    us_customary_specific_speed(specific_speed(
      rpm * 2.0 * pi / 60.0,
      gallons * 231.0 * inch * inch * inch / 60.0,
      feet * 12.0 * inch)),
    by_hand,
    1.0e-14);
}

/// The rim travels pi D in a revolution, and the head coefficient of that speed
/// is the one asked for.
TEST(TurbopumpSimilarityTests, TheRimMovesAtTheSpeedThatTheHeadAsks)
{
  constexpr double head {1740.0};
  constexpr double speed {1500.0};
  const double tip_speed {impeller_tip_speed(head, 0.55)};
  const double revolutions_per_second {speed / (2.0 * pi)};
  EXPECT_RELATIVE(
    pi * impeller_diameter(tip_speed, speed) * revolutions_per_second,
    tip_speed,
    1.0e-14);
  EXPECT_RELATIVE(0.55 * tip_speed * tip_speed, g_0 * head, 1.0e-14);
  EXPECT_RELATIVE(head_coefficient(head, tip_speed), 0.55, 1.0e-14);
}

/// Head is height: a column of liquid of that height weighs on its base with
/// the pressure rise.
TEST(TurbopumpSimilarityTests, HeadIsTheHeightOfAColumn)
{
  constexpr double density {1141.0};
  constexpr double height {250.0};
  const double pressure {simpson(
    [](const double) { return density * g_0; }, 0.0, height, 10)};
  EXPECT_RELATIVE(pressure_rise_from_head(height, density), pressure, 1.0e-14);
  EXPECT_RELATIVE(head_from_pressure_rise(pressure, density), height, 1.0e-14);
}

template <typename Field>
void check_that_the_stage_count_is_the_least()
{
  for (const Field limit : {
    static_cast<Field>(1.0),
    static_cast<Field>(0.1),
    static_cast<Field>(4200.7),
    static_cast<Field>(23144.0 / 3.0)})
  {
    for (std::size_t stages {1}; stages <= 300; ++stages)
    {
      const Field full {static_cast<Field>(stages) * limit};
      EXPECT_EQ(stage_count(full, limit), stages);
      EXPECT_EQ(
        stage_count(full * static_cast<Field>(1.0 + 1.0e-4), limit),
        stages + 1);
      EXPECT_EQ(
        stage_count(full * static_cast<Field>(1.0 - 1.0e-4), limit),
        stages);
    }
  }
}

TEST(TurbopumpSimilarityTests, NoStageIsLoadedAboveItsLimit)
{
  check_that_the_stage_count_is_the_least<double>();
  check_that_the_stage_count_is_the_least<float>();
  EXPECT_EQ(stage_count(1.0e-3, 5000.0), 1u);
  EXPECT_EQ(stage_count(2147483647.0, 1.0), 2147483647u);
  for (const auto& [head, limit] : std::vector<std::array<double, 2>>{
    {0.0, 1.0}, {-1.0, 1.0}, {nan_value, 1.0}, {infinity, 1.0},
    {1.0, 0.0}, {1.0, -1.0}, {1.0, nan_value}, {1.0, infinity},
    {2147483648.0, 1.0}, {1.0e300, 1.0e-300}})
  {
    EXPECT_THROW(stage_count(head, limit), std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// Cavitation
//------------------------------------------------------------------------------

/// An inducer inlet of fixed size. The least pressure on its blades follows
/// from Bernoulli in the fixed frame, up to the inlet, and from the definition
/// of the blade cavitation coefficient in the frame of the blade.
struct InducerInlet
{
  double tip_radius;
  double hub_to_tip_ratio;
  double blade_cavitation_coefficient;
  double volumetric_flow;

  double axial_velocity() const
  {
    return volumetric_flow / (pi * tip_radius * tip_radius *
      (1.0 - hub_to_tip_ratio * hub_to_tip_ratio));
  }

  /// The speed at which that pressure is the vapor pressure:
  /// 2 g_0 NPSH = c_m^2 + K (omega^2 r^2 + c_m^2).
  double speed_at_breakdown(const double suction_head) const
  {
    const double axial_square {axial_velocity() * axial_velocity()};
    const double relative_square {
      (2.0 * g_0 * suction_head - axial_square) / blade_cavitation_coefficient};
    return std::sqrt(relative_square - axial_square) / tip_radius;
  }
};

TEST(TurbopumpSuctionTests, TheSpeedLimitIsWhereTheBladeReachesVaporPressure)
{
  constexpr double suction_head {20.0};
  for (const double coefficient : {0.006, 0.02, 0.1})
  {
    for (const double tip_radius : {0.05, 0.056, 0.07})
    {
      const InducerInlet inlet {tip_radius, 0.3, coefficient, 0.1};
      const double speed {inlet.speed_at_breakdown(suction_head)};
      const double flow_coefficient {
        inlet.axial_velocity() / (speed * tip_radius)};
      const double capability {
        Inducer<double>{0.3, coefficient}
          .suction_specific_speed(flow_coefficient)};
      EXPECT_RELATIVE(
        cavitation_limited_speed(suction_head, 0.1, capability),
        speed,
        1.0e-13);
      EXPECT_RELATIVE(
        required_net_positive_suction_head(speed, 0.1, capability),
        suction_head,
        1.0e-13);
    }
  }
}

/// A larger inlet lowers the velocity of the liquid but raises that of the
/// blade. The size that lets the shaft turn fastest is the one of the best flow
/// coefficient.
TEST(TurbopumpSuctionTests, TheBestInletIsTheFastestOne)
{
  constexpr double suction_head {20.0};
  constexpr double flow {0.1};
  for (const double coefficient : {0.006, 0.02, 0.1})
  {
    for (const double hub_ratio : {0.0, 0.3, 0.5})
    {
      const auto speed_of = [&](const double tip_radius)
      {
        return InducerInlet{tip_radius, hub_ratio, coefficient, flow}
          .speed_at_breakdown(suction_head);
      };
      const double best_radius {location_of_peak(speed_of, 0.045, 0.2)};
      const double best_speed {speed_of(best_radius)};

      const Inducer<double> inducer {hub_ratio, coefficient};
      const double flow_coefficient {inducer.best_flow_coefficient()};
      EXPECT_RELATIVE(
        inducer.inlet_tip_diameter(flow, best_speed, flow_coefficient),
        2.0 * best_radius,
        1.0e-7);
      EXPECT_RELATIVE(
        cavitation_limited_speed(
          suction_head,
          flow,
          inducer.suction_specific_speed(flow_coefficient)),
        best_speed,
        1.0e-13);
    }
  }
}

/// NASA SP-8052 Eq. 8 (p. 12): D = 0.37843 (Q / ((1 - nu^2) n phi))^(1/3) in
/// ft, gal/min and rpm.
TEST(TurbopumpSuctionTests, TheInletDiameterIsThatOfTheNasaMonograph)
{
  constexpr double gallons {2000.0};
  constexpr double rpm {30000.0};
  constexpr double phi {0.08};
  const Inducer<double> inducer {0.35, 0.02};
  EXPECT_RELATIVE(
    inducer.inlet_tip_diameter(
      gallons * gallon_per_minute,
      rpm * revolution_per_minute,
      phi) / foot,
    0.37843 * std::cbrt(gallons / ((1.0 - 0.35 * 0.35) * rpm * phi)),
    1.5e-4);
}

TEST(TurbopumpSuctionTests, ABoilingInletAllowsNoSpeed)
{
  EXPECT_RELATIVE(
    net_positive_suction_head(3.0e5, 1.0e5, 1141.0),
    2.0e5 / (1141.0 * g_0),
    1.0e-14);
  EXPECT_EQ(cavitation_limited_speed(0.0, 0.1, 16.0), 0.0);
  EXPECT_EQ(
    cavitation_limited_speed(
      net_positive_suction_head(1.0e5, 1.1e5, 1141.0), 0.1, 16.0),
    0.0);
  // The speed goes to zero with the head, so the clamp is no jump: a head 256
  // times smaller allows a speed 256^(3/4) = 64 times smaller.
  EXPECT_LT(cavitation_limited_speed(1.0e-12, 0.1, 16.0), 1.0e-6);
  EXPECT_RELATIVE(
    64.0 * cavitation_limited_speed(0.05, 0.1, 16.0),
    cavitation_limited_speed(12.8, 0.1, 16.0),
    1.0e-14);
}

TEST(TurbopumpSuctionTests, AnInducerThatCannotBeIsRefused)
{
  for (const double hub_ratio : {-0.1, 1.0, 1.5, nan_value, infinity})
  {
    EXPECT_THROW(
      (Inducer<double>{hub_ratio, 0.02}),
      std::invalid_argument);
  }
  for (const double coefficient : {0.0, -0.01, nan_value, infinity})
  {
    EXPECT_THROW(
      (Inducer<double>{0.3, coefficient}),
      std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// Impeller
//------------------------------------------------------------------------------

/// Radial blades that guide the liquid perfectly turn it like a rigid body. It
/// leaves with the kinetic energy u^2/2, and the centrifugal field has done
/// int omega^2 r dr = u^2/2 more on it.
TEST(TurbopumpImpellerTests, RadialBladesWithoutSlipMakeARigidRotation)
{
  constexpr double radius {0.09};
  const Impeller<double> impeller {radius, 0.002, pi / 2.0, 1.0};
  for (const double speed : {0.0, 700.0, 3300.0})
  {
    const double work_of_the_centrifugal_field {simpson(
      [speed](const double r) { return speed * speed * r; }, 0.0, radius, 10)};
    const double rim_speed {speed * radius};
    const ImpellerFlow<double> flow {impeller.flow(speed, 0.04, 0.0, 70.0)};
    EXPECT_NEAR(
      g_0 * flow.euler_head,
      work_of_the_centrifugal_field + rim_speed * rim_speed / 2.0,
      1.0e-12 * (1.0 + rim_speed * rim_speed));
  }
}

/// Contract of the module: the Euler head is torque times speed over the weight
/// flow, whatever the angle, slip and swirl.
TEST(TurbopumpImpellerTests, TheShaftPowerIsTheGainOfTheLiquid)
{
  RandomNumbers random {11};
  for (int i {0}; i < 2000; ++i)
  {
    const Impeller<double> impeller {
      random.between(0.02, 0.3),
      random.between(1.0e-3, 2.0e-2),
      random.between(15.0, 90.0) * degree,
      random.between(0.6, 1.0)};
    const double speed {random.between(0.0, 5000.0)};
    const double volumetric_flow {random.between(1.0e-3, 0.5)};
    const double swirl {random.between(-2.0, 2.0)};
    const double density {random.between(60.0, 1500.0)};
    const ImpellerFlow<double> flow {
      impeller.flow(speed, volumetric_flow, swirl, density)};
    const double shaft_power {speed * flow.torque};
    EXPECT_NEAR(
      density * volumetric_flow * g_0 * flow.euler_head,
      shaft_power,
      1.0e-12 * std::abs(shaft_power));
    // What a probe at the exit would read: the velocities of the triangle.
    EXPECT_RELATIVE(flow.tip_speed, speed * impeller.exit_radius(), 1.0e-15);
    EXPECT_RELATIVE(
      flow.meridional_velocity * impeller.exit_flow_area(),
      volumetric_flow,
      1.0e-14);
    const double relative_swirl {flow.tip_speed - flow.tangential_velocity};
    const double slip {(1.0 - impeller.slip_factor()) * flow.tip_speed};
    EXPECT_NEAR(
      (relative_swirl - slip) * std::tan(impeller.exit_blade_angle()),
      flow.meridional_velocity,
      1.0e-10 * (flow.meridional_velocity + flow.tip_speed));
  }
}

/// Stodola's picture: a passage carries an eddy that turns at -omega in the
/// circle of diameter (2 pi r_2 / Z) sin(beta_2). Wiesner's correlation is of
/// that size and has the same dependence on the angle, measured from the
/// tangent.
TEST(TurbopumpImpellerTests, SlipIsOfTheSizeOfTheEddyInAPassage)
{
  for (const std::size_t blades : {6u, 8u, 12u, 24u})
  {
    for (const double angle : {25.0, 40.0, 65.0, 90.0})
    {
      const double eddy {
        pi * std::sin(angle * degree) / static_cast<double>(blades)};
      const double ratio {
        (1.0 - slip_factor(blades, angle * degree, 0.0)) / eddy};
      EXPECT_GT(ratio, 0.5);
      EXPECT_LT(ratio, 1.3);
    }
  }
}

/// Wiesner's correlation in the form of NASA TP-2199 Eqs. B71 and B73 (p. 16),
/// evaluated with mpmath 1.3.0 to 40 digits.
TEST(TurbopumpImpellerTests, SlipFollowsWiesnersCorrelation)
{
  EXPECT_RELATIVE(slip_factor(20, pi / 2, 0.3), 0.87717719738842096, 1e-15);
  EXPECT_RELATIVE(
    slip_factor(6, 25 * degree, 0.66), 0.80558989124112647, 1e-15);
  EXPECT_RELATIVE(
    slip_factor(12, 35 * degree, 0.81), 0.80649399497172523, 1e-15);
  EXPECT_RELATIVE(
    slip_factor(12, 35 * degree, 0.6), 0.86699475165018758, 1e-15);
}

/// Blades that begin at the rim do nothing. Between there and the limiting
/// radius the slip factor falls without a jump or a kink.
TEST(TurbopumpImpellerTests, ShortBladesLoseTheirGripSmoothly)
{
  constexpr double angle {35.0 * degree};
  const double limit {std::exp(-8.16 * std::sin(angle) / 12.0)};
  const double long_blades {slip_factor(12, angle, 0.0)};
  EXPECT_EQ(slip_factor(12, angle, limit), long_blades);
  double previous {long_blades};
  for (int i {1}; i <= 100; ++i)
  {
    const double beyond {i / 101.0};
    const double slip {
      slip_factor(12, angle, limit + beyond * (1.0 - limit))};
    EXPECT_LT(slip, previous);
    // The loss has a triple root at the limit.
    EXPECT_LE(long_blades - slip, 1.0000001 * long_blades * beyond * beyond *
      beyond);
    previous = slip;
  }
  EXPECT_LT(slip_factor(12, angle, 1.0 - 1.0e-9), 1.0e-7);
}

/// NASA TM-106745 Fig. 4 (p. 7), read by eye to 0.01. Eqs. 24 and 25 do not
/// meet exactly.
TEST(TurbopumpImpellerTests, RotorEfficiencyIsTheCurveOfTheFigure)
{
  for (const auto& [speed, efficiency] : std::vector<std::array<double, 2>>{
    {0.1, 0.60}, {0.2, 0.74}, {0.27, 0.80}, {0.7, 0.925}, {1.0, 0.90},
    {1.83, 0.80}, {3.5, 0.60}})
  {
    EXPECT_NEAR(rotor_hydraulic_efficiency(speed), efficiency, 0.012);
  }
  const double step {
    rotor_hydraulic_efficiency(std::nextafter(0.8, 0.0)) -
      rotor_hydraulic_efficiency(0.8)};
  EXPECT_NEAR(step, 0.0084916, 1.0e-12);
  for (const double speed : {0.0999, 3.501, -1.0, nan_value, infinity})
  {
    EXPECT_THROW(rotor_hydraulic_efficiency(speed), std::invalid_argument);
  }
}

TEST(TurbopumpImpellerTests, AnImpellerThatCannotBeIsRefused)
{
  EXPECT_THROW(slip_factor(0, 1.0, 0.5), std::invalid_argument);
  for (const double angle : {0.0, -0.1, 1.6, nan_value})
  {
    EXPECT_THROW(slip_factor(12, angle, 0.5), std::invalid_argument);
    EXPECT_THROW(
      (Impeller<double>{0.1, 0.01, angle, 0.9}), std::invalid_argument);
  }
  for (const double ratio : {-0.1, 1.0, 1.1, nan_value})
  {
    EXPECT_THROW(slip_factor(12, 1.0, ratio), std::invalid_argument);
  }
  // One radial blade: the correlation leaves no grip at all. An inclined one
  // has some.
  EXPECT_THROW(slip_factor(1, pi / 2.0, 0.0), std::invalid_argument);
  EXPECT_RELATIVE(slip_factor(1, pi / 6.0, 0.0), 1.0 - 1.0 / std::sqrt(2.0),
    1.0e-14);
  for (const double bad : {0.0, -1.0, nan_value, infinity})
  {
    EXPECT_THROW(
      (Impeller<double>{bad, 0.01, 1.0, 0.9}), std::invalid_argument);
    EXPECT_THROW(
      (Impeller<double>{0.1, bad, 1.0, 0.9}), std::invalid_argument);
    EXPECT_THROW(
      (Impeller<double>{0.1, 0.01, 1.0, bad}), std::invalid_argument);
  }
  EXPECT_THROW(
    (Impeller<double>{0.1, 0.01, 1.0, 1.001}), std::invalid_argument);
}

//------------------------------------------------------------------------------
// Pump
//------------------------------------------------------------------------------

constexpr PumpDesignPoint<double> fuel_pump {3000.0, 0.04, 5000.0, 0.6};
constexpr double fuel_density {70.0};

/// Shapes with a hump, without one, and with a torque that is highest at
/// shutoff.
std::vector<PumpCharacteristic<double>> pump_shapes()
{
  return {
    PumpCharacteristic<double>::generic_centrifugal(),
    PumpCharacteristic<double>{1.20, -0.36, 0.41},
    PumpCharacteristic<double>{1.30, -0.40, 0.45},
    PumpCharacteristic<double>{1.05, -0.60, 0.50},
    PumpCharacteristic<double>{1.80, -2.00, 1.40}};
}

/// Against a line that only resists, affinity is not put in. It comes out.
TEST(TurbopumpPumpTests, AffinityEmergesAgainstAPureResistance)
{
  for (const PumpCharacteristic<double>& shape : pump_shapes())
  {
    const Pump<double> pump {fuel_pump, shape};
    const DischargeLine<double> line {fuel_density, 0.0, 1.3e9};
    const double base_speed {2000.0};
    const PumpState<double> base {pump.state(
      base_speed, pump.flow_through(base_speed, line), fuel_density)};
    ASSERT_GT(base.volumetric_flow, 0.0);
    for (const double k : {0.01, 0.4, 1.7})
    {
      const PumpState<double> scaled {pump.state(
        k * base_speed,
        pump.flow_through(k * base_speed, line),
        fuel_density)};
      EXPECT_RELATIVE(
        scaled.volumetric_flow, k * base.volumetric_flow, 1.0e-13);
      EXPECT_RELATIVE(scaled.head, k * k * base.head, 1.0e-13);
      EXPECT_RELATIVE(scaled.torque, k * k * base.torque, 1.0e-13);
      EXPECT_RELATIVE(
        scaled.shaft_power, k * k * k * base.shaft_power, 1.0e-13);
      EXPECT_RELATIVE(
        scaled.efficiency().value(), base.efficiency().value(), 1.0e-13);
    }
  }
}

/// The liquid in the line has inertia: L dQ/dt = Delta p - Delta p_s - k Q^2,
/// and the check valve keeps Q from going negative. Started from rest, the
/// column settles at the flow that the closed form gives, or does not move.
TEST(TurbopumpPumpTests, ALiquidColumnComesToRestWhereTheClosedFormSays)
{
  const double design_rise {
    pressure_rise_from_head(fuel_pump.head, fuel_density)};
  // An inertance that makes the time scale of the column one second.
  const double inertance {design_rise / fuel_pump.volumetric_flow};
  const double resistance {0.5 * inertance / fuel_pump.volumetric_flow};
  int open {0};
  int shut {0};
  for (const PumpCharacteristic<double>& shape : pump_shapes())
  {
    const Pump<double> pump {fuel_pump, shape};
    // Speed and static rise over their design values.
    for (const auto& [n, rise] : std::vector<std::array<double, 2>>{
      {0.0, -0.4}, {0.0, 0.2}, {0.4, 0.5}, {0.5, 0.1}, {0.8, -0.3}, {1.0, 0.6},
      {1.3, 0.0}})
    {
      const double speed {n * fuel_pump.speed};
      const DischargeLine<double> line {
        fuel_density, rise * design_rise, resistance};
      const double settled {integrate(
        [&](const double flow)
        {
          return (pump.state(speed, flow, fuel_density).pressure_rise -
            line.static_pressure_rise - line.resistance * flow * flow) /
            inertance;
        },
        0.0,
        60.0,
        3000,
        [](const double flow) { return std::max(0.0, flow); })};
      const double flow {pump.flow_through(speed, line)};
      EXPECT_NEAR(flow, settled, 1.0e-11 * fuel_pump.volumetric_flow);
      (flow > 0.0 ? open : shut) += 1;
    }
  }
  EXPECT_EQ(open, 25);
  EXPECT_EQ(shut, 10);
}

/// A valve that closes throttles the flow to nothing, at rest and at speed,
/// also when the head of the pump rises with flow.
TEST(TurbopumpPumpTests, AClosedValvePassesNothing)
{
  for (const PumpCharacteristic<double>& shape : pump_shapes())
  {
    const Pump<double> pump {fuel_pump, shape};
    for (const double speed : {0.0, 1400.0, 3000.0})
    {
      DischargeLine<double> line {fuel_density, -3.0e5, 1.0e10};
      double wider {pump.flow_through(speed, line)};
      EXPECT_GT(wider, 0.0);
      for (int i {0}; i < 4; ++i)
      {
        line.resistance *= 1.0e4;
        const double flow {pump.flow_through(speed, line)};
        EXPECT_GT(flow, 0.0);
        EXPECT_LT(flow, 0.02 * wider);
        wider = flow;
      }
      line.resistance = infinity;
      EXPECT_EQ(pump.flow_through(speed, line), 0.0);
    }
  }
}

/// A pump whose head rises with flow delivers a finite flow as soon as its
/// check valve opens: here the head is 2 + q/2 - 3 q^2/2, which is 2 again at
/// q = 1/3. When the pressures are equal the valve still holds.
TEST(TurbopumpPumpTests, ACheckValveOpensOntoAFiniteFlow)
{
  const Pump<double> pump {
    fuel_pump, PumpCharacteristic<double>{2.0, -2.5, 1.2}};
  const double design_rise {
    pressure_rise_from_head(fuel_pump.head, fuel_density)};
  const auto flow_against = [&](const double static_pressure_rise)
  {
    return pump.flow_through(
      fuel_pump.speed, {fuel_density, static_pressure_rise, 0.0});
  };
  EXPECT_EQ(flow_against(2.0 * design_rise), 0.0);
  const double nearly {2.0 * design_rise * (1.0 - 1.0e-10)};
  const double flow {flow_against(nearly)};
  EXPECT_RELATIVE(flow, fuel_pump.volumetric_flow / 3.0, 2.0e-9);
  EXPECT_RELATIVE(
    pump.state(fuel_pump.speed, flow, fuel_density).pressure_rise,
    nearly,
    1.0e-14);
}

/// Below its peak the head rises with flow, which a feed system cannot hold.
TEST(TurbopumpPumpTests, TheHeadPeaksWhereTheShapeSays)
{
  int humps {0};
  for (const PumpCharacteristic<double>& shape : pump_shapes())
  {
    const auto head = [&](const double flow_ratio)
    {
      return shape.head_ratio(1.0, flow_ratio);
    };
    const double peak {shape.peak_head_flow_ratio()};
    if (head(0.01) > head(0.0))
    {
      EXPECT_NEAR(peak, location_of_peak(head, 0.0, 2.0), 1.0e-7);
      ++humps;
    }
    else
    {
      EXPECT_EQ(peak, 0.0);
    }
  }
  EXPECT_EQ(humps, 3);
}

/// Liquid that comes back through the pump keeps the affinity laws. It brakes
/// the rotor, at rest with the torque that the same flow forward has on it.
TEST(TurbopumpPumpTests, FlowInReverseBrakesTheRotor)
{
  for (const PumpCharacteristic<double>& shape : pump_shapes())
  {
    const Pump<double> pump {fuel_pump, shape};
    const PumpState<double> base {pump.state(2000.0, -0.015, fuel_density)};
    const PumpState<double> twice {pump.state(4000.0, -0.03, fuel_density)};
    EXPECT_RELATIVE(twice.head, 4.0 * base.head, 1.0e-14);
    EXPECT_RELATIVE(twice.torque, 4.0 * base.torque, 1.0e-14);
    const PumpState<double> shut {pump.state(2000.0, 0.0, fuel_density)};
    EXPECT_GT(base.head, shut.head);
    EXPECT_GE(base.torque, shut.torque);
    for (const double flow : {0.01, 0.07})
    {
      EXPECT_RELATIVE(
        pump.state(0.0, -flow, fuel_density).torque,
        std::abs(pump.state(0.0, flow, fuel_density).torque),
        1.0e-14);
    }
  }
}

/// Useful power over spent power has no meaning when the liquid gains nothing.
TEST(TurbopumpPumpTests, APumpThatDoesNotPumpHasNoEfficiency)
{
  for (const PumpCharacteristic<double>& shape : pump_shapes())
  {
    const Pump<double> pump {fuel_pump, shape};
    // Backward, shut, and so fast through the pump that the head is negative.
    for (const double flow : {-0.01, 0.0, 0.2})
    {
      const PumpState<double> state {pump.state(3000.0, flow, fuel_density)};
      EXPECT_LE(state.hydraulic_power, 0.0);
      EXPECT_FALSE(state.efficiency().has_value());
    }
  }
}

/// The pump at rest is an orifice, and it is the limit of a pump that hardly
/// turns. Nothing is 0/0.
TEST(TurbopumpPumpTests, RestIsTheLimitOfSlowRotation)
{
  for (const PumpCharacteristic<double>& shape : pump_shapes())
  {
    const Pump<double> pump {fuel_pump, shape};
    for (const double flow : {-0.05, -0.01, 0.0, 0.02, 0.08})
    {
      const PumpState<double> at_rest {pump.state(0.0, flow, fuel_density)};
      const PumpState<double> slow {pump.state(1.0e-9, flow, fuel_density)};
      EXPECT_NEAR(at_rest.head, slow.head, 1.0e-8);
      EXPECT_NEAR(at_rest.torque, slow.torque, 1.0e-8);
      EXPECT_EQ(at_rest.shaft_power, 0.0);
      EXPECT_FALSE(at_rest.efficiency().has_value());
      // The head opposes the flow, and doubling the flow makes it fourfold.
      EXPECT_LE(at_rest.hydraulic_power, 0.0);
      EXPECT_NEAR(
        pump.state(0.0, 2.0 * flow, fuel_density).pressure_rise,
        4.0 * at_rest.pressure_rise,
        1.0e-9 * std::abs(at_rest.pressure_rise));
    }
  }
}

/// The design point is the best point of its speed, and at another speed the
/// best point moves along Q proportional to omega.
TEST(TurbopumpPumpTests, TheBestFlowMovesWithTheSpeed)
{
  for (const PumpCharacteristic<double>& shape : pump_shapes())
  {
    const Pump<double> pump {fuel_pump, shape};
    for (const double n : {0.2, 1.0, 1.4})
    {
      const double speed {n * fuel_pump.speed};
      const auto efficiency = [&](const double flow)
      {
        return pump.state(speed, flow, fuel_density).efficiency().value_or(0.0);
      };
      const double design_flow {n * fuel_pump.volumetric_flow};
      const double best {location_of_peak(
        efficiency, 0.2 * design_flow, 1.5 * design_flow)};
      EXPECT_RELATIVE(best, design_flow, 2.0e-7);
      EXPECT_RELATIVE(efficiency(design_flow), fuel_pump.efficiency, 1.0e-13);
    }
  }
}

/// A pump turns shaft work into hydraulic work and heat. The constructor lets a
/// shape pass exactly when no flow makes it give more than it takes, which is
/// checked here on the torque and head themselves.
TEST(TurbopumpPumpTests, OnlyPumpsThatDissipateCanBeBuilt)
{
  RandomNumbers random {5};
  int accepted {0};
  int refused {0};
  for (int i {0}; i < 4000; ++i)
  {
    const double shutoff_head {random.between(0.3, 2.5)};
    const double slope {random.between(-4.0, 0.999 - shutoff_head)};
    const PumpCharacteristic<double> shape {
      shutoff_head, slope, random.between(0.0, 2.5)};
    const double efficiency {random.between(0.2, 1.0)};
    // Shaft power less hydraulic power at n = cos(theta), q = sin(theta).
    double least {infinity};
    for (int j {0}; j <= 2000; ++j)
    {
      const double theta {pi / 2.0 * j / 2000.0};
      const double n {std::cos(theta)};
      const double q {std::sin(theta)};
      least = std::min(
        least,
        n * shape.torque_ratio(n, q) / efficiency - q * shape.head_ratio(n, q));
      // Reversed flow always dissipates.
      EXPECT_GE(
        n * shape.torque_ratio(n, -q) / efficiency +
          q * shape.head_ratio(n, -q),
        0.0);
    }
    const PumpDesignPoint<double> design_point {3000.0, 0.04, 5000.0,
      efficiency};
    if (shape.minimum_dissipation(efficiency) >= 0.0)
    {
      EXPECT_NO_THROW((Pump<double>{design_point, shape}));
      EXPECT_GE(least, -1.0e-14);
      ++accepted;
    }
    else
    {
      EXPECT_THROW((Pump<double>{design_point, shape}), std::invalid_argument);
      EXPECT_LT(least, 1.0e-5);
      ++refused;
    }
  }
  EXPECT_GT(accepted, 1000);
  EXPECT_GT(refused, 100);
}

/// Without any loss at the design point the least dissipation is zero, there,
/// and round-off must not make such a pump a perpetual motion machine.
TEST(TurbopumpPumpTests, APerfectPumpCanBeBuilt)
{
  RandomNumbers random {17};
  for (int i {0}; i < 2000; ++i)
  {
    const double shutoff_head {random.between(0.3, 2.5)};
    const PumpCharacteristic<double> shape {
      shutoff_head,
      random.between(-4.0, 0.999 - shutoff_head),
      random.between(0.0, 2.5)};
    EXPECT_LE(shape.minimum_dissipation(1.0), 1.0e-28);
    PumpDesignPoint<double> perfect {fuel_pump};
    perfect.efficiency = 1.0;
    EXPECT_NO_THROW((Pump<double>{perfect, shape}));
  }
}

/// A liquid whose volume is linear in temperature and does not depend on
/// pressure, v = v_0 (1 + beta (T - T_0)). Then c_p does not depend on pressure
/// either, and entropy and enthalpy are elementary:
///   s = c_p ln(T/T_0) - v_0 beta p,  h = c_p (T - T_0) + v_0 (1 - beta T_0) p.
struct LinearlyExpandingLiquid
{
  double specific_volume;
  double specific_heat;
  double expansion;
  double temperature;

  /// The exit temperature of a pump of this isentropic efficiency, less T_0.
  double rise_through_pump(const double pressure, const double efficiency) const
  {
    const double isentropic_temperature {temperature * std::exp(
      specific_volume * expansion * pressure / specific_heat)};
    const double pressure_term {
      specific_volume * (1.0 - expansion * temperature) * pressure};
    const double isentropic_work {
      specific_heat * (isentropic_temperature - temperature) + pressure_term};
    return (isentropic_work / efficiency - pressure_term) / specific_heat;
  }
};

/// The temperature rise against exact thermodynamics. The formula is of first
/// order in the pressure rise, so its error is of second order: half the rise,
/// a quarter of the error.
TEST(TurbopumpPumpTests, TheTemperatureRiseIsRightToFirstOrder)
{
  constexpr LinearlyExpandingLiquid methane {
    1.0 / 417.7, 3503.0, 3.571e-3, 115.0};
  const PumpedLiquid<double> properties {
    417.7, 3503.0, 3.571e-3, 115.0};
  for (const double efficiency : {1.0, 0.7, 0.4})
  {
    std::array<double, 3> errors {};
    double pressure {4.0e7};
    for (double& error : errors)
    {
      const double exact {methane.rise_through_pump(pressure, efficiency)};
      error = std::abs(
        pump_temperature_rise(pressure, efficiency, properties) - exact);
      EXPECT_LT(error, 0.1 * exact);
      pressure /= 2.0;
    }
    EXPECT_NEAR(errors[0] / errors[1], 4.0, 0.15);
    EXPECT_NEAR(errors[1] / errors[2], 4.0, 0.08);
  }
}

/// Liquid methane from 115 K and 0.4 MPa through 2 MPa at an isentropic
/// efficiency of 0.7: inlet properties and rise from CoolProp 8.1.0.
TEST(TurbopumpPumpTests, TheTemperatureRiseOfMethane)
{
  const PumpedLiquid<double> methane {
    417.717502789889, 3502.8565408163595, 0.0035705624460957795, 115.0};
  EXPECT_RELATIVE(
    pump_temperature_rise(2.0e6, 0.7, methane), 1.1445518927332046, 3.0e-3);
  EXPECT_RELATIVE(
    pump_temperature_rise(2.0e6, 1.0, methane), 0.5563432747457142, 9.0e-3);
}

/// Shaft powers of three staged-combustion engines, Sutton 9e Table 11-3, from
/// the discharge pressures, flows and efficiencies in the same table, in
/// kg/cm^2 and metric horsepower. The inlet pressure is neglected and the
/// densities are round values of cold propellants, so this holds to a tenth
/// only.
TEST(TurbopumpPumpTests, ShaftPowersOfThreeEngines)
{
  constexpr double technical_atmosphere {98066.5};
  constexpr double metric_horsepower {75.0 * g_0};
  struct Row
  {
    double discharge_pressure;
    double mass_flow;
    double efficiency;
    double density;
    double horsepower;
  };
  for (const Row& row : {
    Row {347.0, 173.0, 0.66, 1141.0, 11210.0}, // RD-120, oxygen
    Row {358.0, 73.0, 0.65, 830.0, 6145.0}, // kerosene
    Row {614.0, 1792.0, 0.74, 1141.0, 175600.0}, // RD-170, oxygen
    Row {516.0, 732.0, 0.74, 830.0, 77760.0}, // kerosene
    Row {282.0, 384.0, 0.68, 1440.0, 16150.0}, // RD-253, nitrogen tetroxide
    Row {251.0, 144.0, 0.69, 790.0, 8850.0}}) // dimethylhydrazine
  {
    EXPECT_RELATIVE(
      pump_shaft_power(
        row.mass_flow,
        row.discharge_pressure * technical_atmosphere,
        row.density,
        row.efficiency) / metric_horsepower,
      row.horsepower,
      0.1);
  }
}

TEST(TurbopumpPumpTests, APumpThatCannotBeIsRefused)
{
  for (const double bad : {0.0, -1.0, nan_value, infinity})
  {
    const PumpCharacteristic<double> shape {
      PumpCharacteristic<double>::generic_centrifugal()};
    PumpDesignPoint<double> point {fuel_pump};
    point.speed = bad;
    EXPECT_THROW((Pump<double>{point, shape}), std::invalid_argument);
    point = fuel_pump;
    point.volumetric_flow = bad;
    EXPECT_THROW((Pump<double>{point, shape}), std::invalid_argument);
    point = fuel_pump;
    point.head = bad;
    EXPECT_THROW((Pump<double>{point, shape}), std::invalid_argument);
    point = fuel_pump;
    point.efficiency = bad;
    EXPECT_THROW((Pump<double>{point, shape}), std::invalid_argument);
    EXPECT_THROW(
      (PumpCharacteristic<double>{bad, -5.0, 0.5}), std::invalid_argument);
  }
  PumpDesignPoint<double> point {fuel_pump};
  point.efficiency = 1.0001;
  EXPECT_THROW(
    (Pump<double>{point, PumpCharacteristic<double>::generic_centrifugal()}),
    std::invalid_argument);
  EXPECT_NO_THROW((PumpCharacteristic<double>{1.3, -0.9, 0.0}));
  for (const double torque : {-0.01, nan_value, infinity})
  {
    EXPECT_THROW(
      (PumpCharacteristic<double>{1.3, -0.9, torque}), std::invalid_argument);
  }
  // A head that does not fall at large flow: slope >= 1 - shutoff head.
  for (const double slope : {-0.3, 0.0, nan_value, -infinity})
  {
    EXPECT_THROW(
      (PumpCharacteristic<double>{1.3, slope, 0.5}), std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// Turbine stage
//------------------------------------------------------------------------------

/// A stage with every parameter at random. Blades that face the motion, with an
/// inlet angle beyond 90 degrees, are among them.
TurbineStage<double> random_stage(
  RandomNumbers& random,
  const double greatest_inlet_angle)
{
  return TurbineStage<double>{
    random.between(8.0, 40.0) * degree,
    random.between(10.0, greatest_inlet_angle) * degree,
    random.between(8.0, 60.0) * degree,
    random.between(0.0, 0.8),
    random.between(0.8, 1.0),
    random.between(0.7, 1.0)};
}

/// An ideal impulse blade is a mirror that moves. In its own frame the gas
/// bounces off elastically: the axial velocity stays, the other turns around.
/// What the gas has lost in the fixed frame is the work.
TEST(TurbopumpTurbineStageTests, AnIdealImpulseBladeIsAMovingMirror)
{
  for (const double alpha : {8.0, 20.0, 35.0})
  {
    const double along {std::cos(alpha * degree)};
    const double axial {std::sin(alpha * degree)};
    for (const double fraction : {0.05, 0.3, 0.5, 0.8, 0.99})
    {
      const double blade {fraction * along};
      const double leaving_swirl {blade - (along - blade)};
      const double left_over {leaving_swirl * leaving_swirl + axial * axial};
      const TurbineStage<double> stage {
        TurbineStage<double>::impulse(alpha * degree, blade, 1.0, 1.0)};
      EXPECT_NEAR(stage.diagram_efficiency(blade), 1.0 - left_over, 1.0e-14);
    }
  }
}

/// Contract of the module: the best U/C_0 of the ideal impulse stage is
/// cos(alpha_1) / 2, with the efficiency cos^2(alpha_1), among the stages that
/// the gas enters without incidence.
TEST(TurbopumpTurbineStageTests, TheBestImpulseStageRunsAtHalfTheGasSpeed)
{
  for (const double alpha : {8.0, 14.0, 20.0, 35.0})
  {
    const double along {std::cos(alpha * degree)};
    const auto efficiency = [alpha](const double velocity_ratio)
    {
      return TurbineStage<double>::impulse(
        alpha * degree, velocity_ratio, 1.0, 1.0)
        .diagram_efficiency(velocity_ratio);
    };
    const double best {location_of_peak(efficiency, 0.01, 0.99 * along)};
    EXPECT_NEAR(best, along / 2.0, 1.0e-7);
    EXPECT_NEAR(efficiency(best), along * along, 1.0e-13);
  }
}

/// The torque of an impulse stage falls on a straight line, so it starts with
/// twice the torque it has at its best speed, whatever the losses.
TEST(TurbopumpTurbineStageTests, AnImpulseStageStartsWithTwiceItsBestTorque)
{
  for (const double phi_n : {1.0, 0.96})
  {
    for (const double phi_b : {1.0, 0.84, 0.6})
    {
      const TurbineStage<double> stage {
        TurbineStage<double>::impulse(18.0 * degree, 0.44, phi_n, phi_b)};
      EXPECT_RELATIVE(
        stage.best_velocity_ratio(),
        stage.runaway_velocity_ratio() / 2.0,
        1.0e-14);
      EXPECT_RELATIVE(
        stage.torque_coefficient(0.0),
        2.0 * stage.torque_coefficient(stage.best_velocity_ratio()),
        1.0e-14);
    }
  }
}

/// Every joule per kilogram is accounted for, at rest, at work, beyond runaway,
/// and where the gas cannot enter the blades. No loss is negative.
TEST(TurbopumpTurbineStageTests, TheEnergyOfTheGasIsSpentExactlyOnce)
{
  RandomNumbers random {3};
  int turned_away {0};
  for (int i {0}; i < 5000; ++i)
  {
    const TurbineStage<double> stage {random_stage(random, 135.0)};
    for (const double part : {0.0, 0.3, 0.7, 1.0, 1.8, 4.0})
    {
      const double nu {part * stage.runaway_velocity_ratio()};
      const StageEnergy<double> energy {stage.energy(nu)};
      EXPECT_NEAR(
        energy.work + energy.nozzle_loss + energy.incidence_loss +
          energy.blade_loss + energy.leaving_energy,
        1.0,
        1.0e-14 * (1.0 + 8.0 * nu * nu));
      EXPECT_GE(energy.nozzle_loss, 0.0);
      EXPECT_GE(energy.incidence_loss, 0.0);
      EXPECT_GE(energy.blade_loss, 0.0);
      EXPECT_GE(energy.leaving_energy, 0.0);
      EXPECT_EQ(energy.work, stage.diagram_efficiency(nu));
      // The gas cannot enter when its velocity along the blade is negative.
      const double from_nozzle {stage.nozzle_velocity_coefficient() *
        std::sqrt(1.0 - stage.degree_of_reaction())};
      turned_away += std::cos(stage.blade_inlet_angle()) *
        (from_nozzle * std::cos(stage.nozzle_angle()) - nu) +
        std::sin(stage.blade_inlet_angle()) * from_nozzle *
          std::sin(stage.nozzle_angle()) < 0.0 ? 1 : 0;
    }
  }
  EXPECT_GT(turned_away, 1000);
}

/// Gas and blades that are both k times as fast make a triangle k times as
/// large, also when a part of the drop is left for the blades.
TEST(TurbopumpTurbineStageTests, TheTriangleGrowsWithTheVelocities)
{
  RandomNumbers random {29};
  for (int i {0}; i < 200; ++i)
  {
    const TurbineStage<double> stage {random_stage(random, 135.0)};
    const double nu {random.between(0.0, 1.2)};
    const double unit {stage.torque_coefficient(nu)};
    for (const double spouting_velocity : {0.5, 1700.0})
    {
      EXPECT_NEAR(
        stage.tangential_velocity_change(
          spouting_velocity, nu * spouting_velocity),
        spouting_velocity * unit,
        1.0e-14 * spouting_velocity);
    }
  }
}

/// Torque falls with speed all the way, through zero at the runaway ratio, and
/// the best ratio is where a search finds the largest efficiency.
TEST(TurbopumpTurbineStageTests, TorqueFallsWithSpeedAndEfficiencyHasOnePeak)
{
  RandomNumbers random {23};
  for (int i {0}; i < 400; ++i)
  {
    const TurbineStage<double> stage {random_stage(random, 90.0)};
    const double runaway {stage.runaway_velocity_ratio()};
    double previous {stage.torque_coefficient(0.0)};
    EXPECT_GT(previous, 0.0);
    for (int j {1}; j <= 60; ++j)
    {
      const double torque {stage.torque_coefficient(j * runaway / 40.0)};
      EXPECT_LT(torque, previous);
      previous = torque;
    }
    EXPECT_NEAR(stage.torque_coefficient(runaway), 0.0, 1.0e-15);
    EXPECT_NEAR(
      stage.best_velocity_ratio(),
      location_of_peak(
        [&stage](const double nu) { return stage.diagram_efficiency(nu); },
        0.0,
        runaway),
      2.0e-7);
  }
}

/// With 50 percent reaction the gas meets blades at 90 degrees when they move
/// as fast as it swirls, cos(alpha_1)/sqrt(2). All the work is then done by the
/// expansion in the blades, and the efficiency is cos^2 sqrt(1 + sin^2).
TEST(TurbopumpTurbineStageTests, AReactionStageWantsAFasterBlade)
{
  for (const double alpha : {12.0, 20.0, 30.0})
  {
    const double cosine {std::cos(alpha * degree)};
    const double sine {std::sin(alpha * degree)};
    const double swirl {cosine / std::sqrt(2.0)};
    const TurbineStage<double> stage {
      TurbineStage<double>::half_reaction(alpha * degree, swirl, 1.0, 1.0)};
    EXPECT_NEAR(stage.blade_inlet_angle(), pi / 2.0, 1.0e-15);
    EXPECT_RELATIVE(
      stage.diagram_efficiency(swirl),
      cosine * cosine * std::sqrt(1.0 + sine * sine),
      1.0e-14);
    EXPECT_NEAR(stage.energy(swirl).incidence_loss, 0.0, 1.0e-30);
    // The peak of these blades lies a little above that ratio.
    EXPECT_GT(stage.best_velocity_ratio(), swirl);
  }
}

/// Among the designs without incidence the best reaction stage turns sqrt(2)
/// times as fast as the best impulse stage when the gas enters nearly along the
/// motion. The excess at a larger angle is of the order of sin^2(alpha_1).
TEST(TurbopumpTurbineStageTests, TheBestReactionStageIsTheRootOfTwoFaster)
{
  for (const double alpha : {1.0, 2.0, 5.0, 10.0})
  {
    const double best {location_of_peak(
      [alpha](const double velocity_ratio)
      {
        return TurbineStage<double>::half_reaction(
          alpha * degree, velocity_ratio, 1.0, 1.0)
          .diagram_efficiency(velocity_ratio);
      },
      0.4,
      1.0)};
    const double excess {
      best / (std::cos(alpha * degree) / 2.0) / std::sqrt(2.0) - 1.0};
    const double sine {std::sin(alpha * degree)};
    // Newton's step from cos(alpha_1)/sqrt(2) is sin^2/2 of that ratio.
    EXPECT_NEAR(excess / (sine * sine), 0.5, sine * sine + 1.0e-3);
  }
}

TEST(TurbopumpTurbineStageTests, AStageThatCannotBeIsRefused)
{
  const auto stage = [](
    const double nozzle,
    const double inlet,
    const double exit,
    const double reaction,
    const double phi_n,
    const double phi_b)
  {
    return TurbineStage<double>{nozzle, inlet, exit, reaction, phi_n, phi_b};
  };
  EXPECT_NO_THROW(stage(0.3, 0.6, 0.6, 0.0, 1.0, 1.0));
  for (const double bad : {0.0, -0.1, nan_value, infinity})
  {
    EXPECT_THROW(stage(bad, 0.6, 0.6, 0.0, 1.0, 1.0), std::invalid_argument);
    EXPECT_THROW(stage(0.3, bad, 0.6, 0.0, 1.0, 1.0), std::invalid_argument);
    EXPECT_THROW(stage(0.3, 0.6, bad, 0.0, 1.0, 1.0), std::invalid_argument);
    EXPECT_THROW(stage(0.3, 0.6, 0.6, 0.0, bad, 1.0), std::invalid_argument);
    EXPECT_THROW(stage(0.3, 0.6, 0.6, 0.0, 1.0, bad), std::invalid_argument);
    EXPECT_THROW(
      TurbineStage<double>::impulse(0.3, bad, 1.0, 1.0),
      std::invalid_argument);
    EXPECT_THROW(
      TurbineStage<double>::half_reaction(0.3, bad, 1.0, 1.0),
      std::invalid_argument);
  }
  EXPECT_THROW(
    stage(pi / 2.0, 0.6, 0.6, 0.0, 1.0, 1.0), std::invalid_argument);
  EXPECT_THROW(stage(0.3, pi, 0.6, 0.0, 1.0, 1.0), std::invalid_argument);
  EXPECT_THROW(
    stage(0.3, 0.6, pi / 2.0, 0.0, 1.0, 1.0), std::invalid_argument);
  for (const double reaction : {-0.1, 1.0, nan_value})
  {
    EXPECT_THROW(
      stage(0.3, 0.6, 0.6, reaction, 1.0, 1.0), std::invalid_argument);
  }
  EXPECT_THROW(stage(0.3, 0.6, 0.6, 0.0, 1.001, 1.0), std::invalid_argument);
  EXPECT_THROW(stage(0.3, 0.6, 0.6, 0.0, 1.0, 1.001), std::invalid_argument);
  // Blades as fast as the swirl of the gas.
  EXPECT_THROW(
    TurbineStage<double>::impulse(0.3, std::cos(0.3), 1.0, 1.0),
    std::invalid_argument);
  // Flat blades that face the motion, without friction, brake nothing.
  EXPECT_THROW(
    stage(0.3, pi - 1.0e-6, 1.0e-6, 0.0, 1.0, 1.0), std::invalid_argument);
}

//------------------------------------------------------------------------------
// Turbine
//------------------------------------------------------------------------------

const WorkingGas<double> hydrogen {4124.2, 1.4};
const TurbineSupply<double> expander_supply {5.6e6, 215.0, 4.0e6};
const TurbineSupply<double> gas_generator_supply {6.0e6, 900.0, 3.0e5};

TurbineStage<double> impulse_stage()
{
  return TurbineStage<double>::impulse(18.0 * degree, 0.45, 0.97, 0.84);
}

TurbineStage<double> reaction_stage()
{
  return TurbineStage<double>::half_reaction(20.0 * degree, 0.65, 0.98, 0.95);
}

/// A gas that leaves a reservoir: its state at a pressure follows from entropy
/// and energy. No critical ratio and no flow function appear.
struct ExpandingGas
{
  double gas_constant;
  double gamma;
  double pressure;
  double temperature;

  double enthalpy_drop(const double p) const
  {
    return gamma * gas_constant / (gamma - 1.0) * (temperature -
      temperature_at(p));
  }

  double temperature_at(const double p) const
  {
    return temperature * std::pow(p / pressure, (gamma - 1.0) / gamma);
  }

  /// The static pressure after an isentropic drop of this size.
  double pressure_after(const double drop) const
  {
    const double specific_heat {gamma * gas_constant / (gamma - 1.0)};
    return pressure * std::pow(
      1.0 - drop / (specific_heat * temperature), gamma / (gamma - 1.0));
  }

  double mass_flux(const double p) const
  {
    return p / (gas_constant * temperature_at(p)) *
      std::sqrt(2.0 * enthalpy_drop(p));
  }

  /// What a throat passes against a back pressure: the largest flux of all
  /// pressures down to it.
  double throat_flux(const double back_pressure) const
  {
    const double at_peak {location_of_peak(
      [this](const double p) { return mass_flux(p); },
      0.2 * pressure,
      0.99 * pressure)};
    return mass_flux(std::max(at_peak, back_pressure));
  }
};

/// The first row takes (1 - R)/N of the isentropic drop and passes what a
/// throat passes against the pressure behind that drop.
TEST(TurbopumpTurbineTests, TheFirstRowPassesTheLargestFluxItCan)
{
  int choked {0};
  int unchoked {0};
  for (const double gamma : {1.1, 1.25, 1.4})
  {
    const WorkingGas<double> gas {700.0, gamma};
    for (const TurbineStage<double>& stage :
      {impulse_stage(), reaction_stage()})
    {
      for (const std::size_t stages : {1u, 2u, 3u})
      {
        const Turbine<double> turbine {gas, stage, stages, 0.1, 2.0e-3, 0.9};
        for (const double ratio : {1.01, 1.4, 2.0, 5.0, 20.0})
        {
          const ExpandingGas expansion {700.0, gamma, 6.0e6, 900.0};
          const double drop {(1.0 - stage.degree_of_reaction()) /
            static_cast<double>(stages) *
            expansion.enthalpy_drop(6.0e6 / ratio)};
          const double behind_the_row {expansion.pressure_after(drop)};
          const TurbineState<double> state {
            turbine.state(800.0, {6.0e6, 900.0, 6.0e6 / ratio})};
          EXPECT_RELATIVE(
            state.mass_flow,
            2.0e-3 * expansion.throat_flux(behind_the_row),
            1.0e-11);
          (state.choked ? choked : unchoked) += 1;
          EXPECT_EQ(
            state.choked,
            behind_the_row < 6.0e6 * std::pow(
              2.0 / (gamma + 1.0), gamma / (gamma - 1.0)));
        }
      }
    }
  }
  EXPECT_GT(choked, 15);
  EXPECT_GT(unchoked, 40);
}

/// At a small pressure ratio the gas does not notice that it is one, and the
/// turbine is a water wheel: C_0^2 = 2 Delta p / rho.
TEST(TurbopumpTurbineTests, ASmallPressureRatioMakesAWaterWheel)
{
  const Turbine<double> turbine {
    hydrogen, reaction_stage(), 3, 0.08, 1.5e-3, 1.0};
  constexpr double outlet {4.0e6};
  constexpr double difference {4.0};
  const TurbineSupply<double> supply {outlet + difference, 250.0, outlet};
  const double density {outlet / (4124.2 * 250.0)};
  const TurbineState<double> state {turbine.state(1.0, supply)};
  EXPECT_RELATIVE(
    state.spouting_velocity, std::sqrt(2.0 * difference / density), 1.0e-6);
  EXPECT_RELATIVE(
    state.mass_flow,
    1.5e-3 * std::sqrt(2.0 * density * difference * 0.5 / 3.0),
    1.0e-6);
  EXPECT_FALSE(state.choked);
}

/// Contract of the module: the shaft gets what the gas loses.
TEST(TurbopumpTurbineTests, TheShaftGetsWhatTheGasLoses)
{
  RandomNumbers random {31};
  for (int i {0}; i < 2000; ++i)
  {
    const double gamma {random.between(1.05, 1.66)};
    const double gas_constant {random.between(250.0, 4200.0)};
    const Turbine<double> turbine {
      WorkingGas<double>{gas_constant, gamma},
      random_stage(random, 120.0),
      1 + static_cast<std::size_t>(random.between(0.0, 3.0)),
      random.between(0.03, 0.4),
      random.between(1.0e-4, 1.0e-2),
      random.between(0.5, 1.0)};
    const TurbineSupply<double> supply {
      random.between(2.0e6, 5.0e7),
      random.between(200.0, 1100.0),
      random.between(1.0e5, 1.9e6)};
    const double speed {
      random.between(0.0, 1.3) * turbine.runaway_speed(supply)};
    const TurbineState<double> state {turbine.state(speed, supply)};
    const double specific_heat {gamma / (gamma - 1.0) * gas_constant};
    const double available {
      state.mass_flow * state.spouting_velocity * state.spouting_velocity /
        2.0};
    const double tolerance {1.0e-12 * available};
    EXPECT_EQ(state.power, speed * state.torque);
    EXPECT_NEAR(
      state.mass_flow * specific_heat *
        (supply.inlet_temperature - state.exit_temperature),
      state.power,
      tolerance * specific_heat * supply.inlet_temperature * 2.0 /
        (state.spouting_velocity * state.spouting_velocity));
    EXPECT_NEAR(state.efficiency * available, state.power, tolerance);
    // The best the gas could do is the isentropic end state.
    const ExpandingGas expansion {
      gas_constant, gamma, supply.inlet_pressure, supply.inlet_temperature};
    EXPECT_GT(
      state.exit_temperature,
      expansion.temperature_at(supply.outlet_pressure));
    EXPECT_RELATIVE(
      state.spouting_velocity * state.spouting_velocity / 2.0,
      expansion.enthalpy_drop(supply.outlet_pressure),
      1.0e-12);
  }
}

/// The same turbine built from separate one-stage turbines, each fed with the
/// gas that the one before it has left, at its real temperature. The losses of
/// the first stage reheat the gas for the second, which the module neglects: it
/// is 1.2 percent low at a pressure ratio of 2 and 7.4 percent at 20.
TEST(TurbopumpTurbineTests, SeparateStagesDoALittleMoreWork)
{
  struct Case
  {
    double gamma;
    double ratio;
    double stage_efficiency;
    double excess;
  };
  for (const Case& at : {
    Case {1.3, 2.0, 0.7, 0.0120}, Case {1.35, 20.0, 0.6, 0.0740}})
  {
    const WorkingGas<double> gas {1500.0, at.gamma};
    const ExpandingGas expansion {1500.0, at.gamma, 1.0, 900.0};
    const double half_drop {expansion.enthalpy_drop(1.0 / at.ratio) / 2.0};
    const double between {expansion.pressure_after(half_drop)};
    const double first {
      turbine_power(gas, 1.0, 900.0, 1.0 / between, at.stage_efficiency)};
    EXPECT_RELATIVE(first, at.stage_efficiency * half_drop, 1.0e-13);
    const double reheated {900.0 - first / gas.specific_heat()};
    const double second {turbine_power(
      gas, 1.0, reheated, between * at.ratio, at.stage_efficiency)};
    EXPECT_NEAR(
      (first + second) /
        turbine_power(gas, 1.0, 900.0, at.ratio, at.stage_efficiency) - 1.0,
      at.excess,
      5.0e-4);
  }
}

/// A cycle asks for a pressure ratio, a test gives an efficiency. Both go back
/// through the turbine to what was asked.
TEST(TurbopumpTurbineTests, DesignQuestionsLeadBackToTheirAnswers)
{
  for (const std::size_t stages : {1u, 2u})
  {
    for (const TurbineSupply<double>& supply :
      {expander_supply, gas_generator_supply})
    {
      constexpr double mass_flow {2.7};
      constexpr double efficiency {0.55};
      constexpr double velocity_ratio {0.28};
      constexpr double mean_radius {0.075};
      const TurbineStage<double> stage {impulse_stage()};
      const Turbine<double> turbine {
        hydrogen,
        stage,
        stages,
        mean_radius,
        turbine_nozzle_area(hydrogen, stage, stages, mass_flow, supply),
        shaft_work_fraction(stage, stages, velocity_ratio, efficiency)};
      const double speed {velocity_ratio * hydrogen.spouting_velocity(
        supply.inlet_temperature,
        supply.pressure_ratio()) / mean_radius};
      const TurbineState<double> state {turbine.state(speed, supply)};
      EXPECT_RELATIVE(state.mass_flow, mass_flow, 1.0e-14);
      EXPECT_RELATIVE(state.efficiency, efficiency, 1.0e-13);
      EXPECT_RELATIVE(
        turbine_power(
          hydrogen,
          mass_flow,
          supply.inlet_temperature,
          supply.pressure_ratio(),
          efficiency),
        state.power,
        1.0e-13);
      EXPECT_RELATIVE(
        turbine_pressure_ratio(
          hydrogen,
          mass_flow,
          supply.inlet_temperature,
          state.power,
          efficiency),
        supply.inlet_pressure / supply.outlet_pressure,
        1.0e-12);
    }
  }
}

TEST(TurbopumpTurbineTests, NothingHappensWithoutAPressureRatio)
{
  const Turbine<double> turbine {
    hydrogen, impulse_stage(), 2, 0.075, 1.0e-3, 0.9};
  for (const double outlet : {5.0e6, 6.0e6})
  {
    const TurbineSupply<double> supply {5.0e6, 300.0, outlet};
    EXPECT_EQ(supply.pressure_ratio(), 1.0);
    EXPECT_EQ(turbine.mass_flow(supply), 0.0);
    EXPECT_EQ(turbine.runaway_speed(supply), 0.0);
    const TurbineState<double> state {turbine.state(2000.0, supply)};
    EXPECT_EQ(state.mass_flow, 0.0);
    EXPECT_EQ(state.spouting_velocity, 0.0);
    EXPECT_EQ(state.torque, 0.0);
    EXPECT_EQ(state.power, 0.0);
    EXPECT_EQ(state.exit_temperature, 300.0);
    EXPECT_EQ(state.efficiency, 0.0);
    EXPECT_FALSE(state.choked);
    EXPECT_THROW(
      turbine_nozzle_area(hydrogen, impulse_stage(), 2, 1.0, supply),
      std::invalid_argument);
  }
}

TEST(TurbopumpTurbineTests, ATurbineThatCannotBeIsRefused)
{
  const TurbineStage<double> stage {impulse_stage()};
  for (const double bad : {0.0, -1.0, nan_value, infinity})
  {
    EXPECT_THROW((WorkingGas<double>{bad, 1.4}), std::invalid_argument);
    EXPECT_THROW((WorkingGas<double>{4124.0, bad}), std::invalid_argument);
    EXPECT_THROW(
      (Turbine<double>{hydrogen, stage, 1, bad, 1.0e-3, 0.9}),
      std::invalid_argument);
    EXPECT_THROW(
      (Turbine<double>{hydrogen, stage, 1, 0.1, bad, 0.9}),
      std::invalid_argument);
    EXPECT_THROW(
      (Turbine<double>{hydrogen, stage, 1, 0.1, 1.0e-3, bad}),
      std::invalid_argument);
    EXPECT_THROW(
      turbine_nozzle_area(hydrogen, stage, 1, bad, expander_supply),
      std::invalid_argument);
    EXPECT_THROW(
      shaft_work_fraction(stage, 1, bad, 0.5), std::invalid_argument);
    EXPECT_THROW(
      shaft_work_fraction(stage, 1, 0.3, bad), std::invalid_argument);
  }
  EXPECT_THROW((WorkingGas<double>{4124.0, 1.0}), std::invalid_argument);
  EXPECT_NO_THROW((WorkingGas<double>{4124.0, 1.001}));
  EXPECT_THROW(
    (Turbine<double>{hydrogen, stage, 0, 0.1, 1.0e-3, 0.9}),
    std::invalid_argument);
  EXPECT_THROW(
    (Turbine<double>{hydrogen, stage, 1, 0.1, 1.0e-3, 1.01}),
    std::invalid_argument);
  EXPECT_THROW(
    turbine_nozzle_area(hydrogen, stage, 0, 1.0, expander_supply),
    std::invalid_argument);
  EXPECT_THROW(shaft_work_fraction(stage, 0, 0.3, 0.5), std::invalid_argument);
  // What the triangles give and no more.
  const double diagram {stage.diagram_efficiency(0.3)};
  EXPECT_EQ(shaft_work_fraction(stage, 1, 0.3, diagram), 1.0);
  EXPECT_THROW(
    shaft_work_fraction(stage, 1, 0.3, 1.001 * diagram),
    std::invalid_argument);
  // More than the triangles give, and beyond runaway.
  EXPECT_THROW(shaft_work_fraction(stage, 1, 0.1, 0.9), std::invalid_argument);
  EXPECT_THROW(shaft_work_fraction(stage, 1, 1.5, 0.5), std::invalid_argument);
  // All the enthalpy of 1 kg/s at 300 K, and a negative power.
  const double everything {hydrogen.specific_heat() * 300.0};
  EXPECT_NO_THROW(
    turbine_pressure_ratio(hydrogen, 1.0, 300.0, 0.999 * everything, 1.0));
  EXPECT_EQ(turbine_pressure_ratio(hydrogen, 1.0, 300.0, 0.0, 1.0), 1.0);
  for (const double power : {everything, -1.0, nan_value})
  {
    EXPECT_THROW(
      turbine_pressure_ratio(hydrogen, 1.0, 300.0, power, 1.0),
      std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// The shaft
//------------------------------------------------------------------------------

/// A hydrogen turbopump of the size of the RL10: one turbine of two stages, one
/// pump.
Turbine<double> expander_turbine()
{
  const TurbineStage<double> stage {impulse_stage()};
  return Turbine<double>{
    hydrogen,
    stage,
    2,
    0.075,
    turbine_nozzle_area(hydrogen, stage, 2, 2.75, expander_supply),
    0.92};
}

const Rotor<double> light_rotor {8.8e-3, 2.3};

/// The flow that the fuel pump puts through this line at design speed is its
/// design flow.
DischargeLine<double> line_through_the_design_point(const double static_share)
{
  const double rise {pressure_rise_from_head(fuel_pump.head, fuel_density)};
  return DischargeLine<double>{
    fuel_density,
    static_share * rise,
    (1.0 - static_share) * rise /
      (fuel_pump.volumetric_flow * fuel_pump.volumetric_flow)};
}

Turbopump<double, 1> expander_turbopump()
{
  return Turbopump<double, 1>{
    expander_turbine(),
    {ShaftPump<double>{
      Pump<double>{
        fuel_pump, PumpCharacteristic<double>::generic_centrifugal()},
      1.0}},
    light_rotor};
}

/// The time from one speed to another is int J d omega / N(omega). RK4 on the
/// rotor equation, for that long, arrives at that speed.
TEST(TurbopumpRotorTests, TheRunUpTakesTheTimeOfTheTorqueCurve)
{
  const Turbopump<double, 1> machine {expander_turbopump()};
  const std::array<DischargeLine<double>, 1> lines {
    line_through_the_design_point(0.0)};
  const double final_speed {machine.steady_speed(expander_supply, lines)};
  const double nearly_there {0.99 * final_speed};
  const double time {simpson(
    [&](const double speed)
    {
      return light_rotor.moment_of_inertia() /
        machine.state(speed, expander_supply, lines).net_torque;
    },
    0.0,
    nearly_there,
    20000)};
  EXPECT_RELATIVE(
    integrate(
      [&](const double speed)
      {
        return machine.state(speed, expander_supply, lines)
          .angular_acceleration;
      },
      0.0,
      time,
      4000),
    nearly_there,
    1.0e-9);
}

/// Contract of the module: the steady speed is a fixed point of the rotor
/// equation. It also attracts: from above and below the rotor returns.
TEST(TurbopumpRotorTests, TheSteadySpeedIsAnAttractingFixedPoint)
{
  const Turbopump<double, 1> machine {expander_turbopump()};
  for (const double static_share : {-0.1, 0.0, 0.5})
  {
    const std::array<DischargeLine<double>, 1> lines {
      line_through_the_design_point(static_share)};
    const double steady {machine.steady_speed(expander_supply, lines)};
    const auto acceleration = [&](const double speed)
    {
      return machine.state(speed, expander_supply, lines).angular_acceleration;
    };
    EXPECT_RELATIVE(
      integrate(acceleration, steady, 1.0, 1000), steady, 1.0e-13);
    EXPECT_RELATIVE(
      integrate(acceleration, 1.5 * steady, 2.0, 4000), steady, 1.0e-11);
    EXPECT_RELATIVE(
      integrate(acceleration, 0.0, 2.0, 4000), steady, 1.0e-11);
  }
}

/// The power of the turbine goes into the liquid, into drag and into the
/// rotor, at every speed.
TEST(TurbopumpRotorTests, ThePowerOfTheTurbineIsAccountedFor)
{
  const Turbopump<double, 1> machine {expander_turbopump()};
  const std::array<DischargeLine<double>, 1> lines {
    line_through_the_design_point(0.4)};
  const double steady {machine.steady_speed(expander_supply, lines)};
  for (const double share : {0.1, 0.5, 1.0, 1.2})
  {
    const double speed {share * steady};
    const TurbopumpState<double, 1> state {
      machine.state(speed, expander_supply, lines)};
    const double absorbed {
      state.pumps[0].shaft_power + light_rotor.drag_torque() * speed};
    const double into_the_rotor {light_rotor.moment_of_inertia() * speed *
      state.angular_acceleration};
    EXPECT_NEAR(
      state.turbine.power, absorbed + into_the_rotor, 1.0e-11 *
        state.turbine.power);
    const double error {
      power_balance_error(state.turbine.power, absorbed).value()};
    EXPECT_NEAR(error, into_the_rotor / state.turbine.power, 1.0e-13);
    if (share == 1.0)
    {
      EXPECT_NEAR(error, 0.0, 1.0e-13);
    }
    else
    {
      EXPECT_EQ(error > 0.0, share < 1.0);
    }
  }
  EXPECT_EQ(power_balance_error(0.5, 0.375).value(), 0.25);
  EXPECT_FALSE(power_balance_error(0.0, 10.0).has_value());
  EXPECT_FALSE(power_balance_error(-5.0, 10.0).has_value());
  EXPECT_FALSE(power_balance_error(nan_value, 10.0).has_value());
}

/// The shaft cannot tell a pump behind gears from a pump that was designed for
/// the speed of the shaft.
TEST(TurbopumpRotorTests, AGearedPumpEqualsADirectPumpOfScaledSpeed)
{
  constexpr double gear {0.4};
  PumpDesignPoint<double> behind_gears {fuel_pump};
  behind_gears.speed = gear * fuel_pump.speed;
  const PumpCharacteristic<double> shape {
    PumpCharacteristic<double>::generic_centrifugal()};
  const Turbopump<double, 1> geared {
    expander_turbine(),
    {ShaftPump<double>{Pump<double>{behind_gears, shape}, gear}},
    light_rotor};
  const Turbopump<double, 1> direct {expander_turbopump()};
  const std::array<DischargeLine<double>, 1> lines {
    line_through_the_design_point(0.3)};
  for (const double speed : {0.0, 900.0, 2500.0, 4000.0})
  {
    const auto a = geared.state(speed, expander_supply, lines);
    const auto b = direct.state(speed, expander_supply, lines);
    EXPECT_NEAR(a.load_torque, b.load_torque, 1.0e-12 * 250.0);
    EXPECT_NEAR(a.net_torque, b.net_torque, 1.0e-12 * 500.0);
    EXPECT_NEAR(
      a.pumps[0].volumetric_flow, b.pumps[0].volumetric_flow, 1.0e-15);
    // The pump itself turns slower and is loaded more.
    EXPECT_NEAR(
      gear * a.pumps[0].torque, b.pumps[0].torque, 1.0e-12 * 250.0);
  }
  EXPECT_RELATIVE(
    geared.steady_speed(expander_supply, lines),
    direct.steady_speed(expander_supply, lines),
    1.0e-12);
}

/// Two pumps of half the flow, each with its own line of four times the
/// resistance, are one pump.
TEST(TurbopumpRotorTests, TwoHalfPumpsEqualOnePump)
{
  PumpDesignPoint<double> half {fuel_pump};
  half.volumetric_flow = fuel_pump.volumetric_flow / 2.0;
  const ShaftPump<double> pump {
    Pump<double>{half, PumpCharacteristic<double>::generic_centrifugal()}, 1.0};
  const Turbopump<double, 2> twin {
    expander_turbine(), {pump, pump}, light_rotor};
  const DischargeLine<double> line {line_through_the_design_point(0.3)};
  DischargeLine<double> half_line {line};
  half_line.resistance = 4.0 * line.resistance;
  EXPECT_RELATIVE(
    twin.steady_speed(expander_supply, {half_line, half_line}),
    expander_turbopump().steady_speed(expander_supply, {line}),
    1.0e-12);
}

/// A shaft without a pump runs up until the gas no longer pushes the blades.
TEST(TurbopumpRotorTests, AFreeTurbineRunsAway)
{
  const Turbopump<double, 0> free {
    expander_turbine(), {}, Rotor<double>{8.8e-3, 0.0}};
  const double runaway {free.turbine().runaway_speed(expander_supply)};
  EXPECT_RELATIVE(free.steady_speed(expander_supply, {}), runaway, 1.0e-14);
  EXPECT_RELATIVE(
    integrate(
      [&](const double speed)
      {
        return free.state(speed, expander_supply, {}).angular_acceleration;
      },
      0.0,
      8.0,
      4000),
    runaway,
    1.0e-12);
}

/// Drag at rest is static friction: it holds the rotor against any smaller
/// torque and does not turn it.
TEST(TurbopumpRotorTests, StaticFrictionHoldsAndDoesNotDrive)
{
  const Rotor<double> rotor {0.01, 2.0};
  EXPECT_EQ(rotor.angular_acceleration(0.0, 1.9, 0.0), 0.0);
  EXPECT_EQ(rotor.angular_acceleration(0.0, 0.0, 0.0), 0.0);
  EXPECT_EQ(rotor.angular_acceleration(0.0, 1.0, 50.0), 0.0);
  EXPECT_RELATIVE(rotor.angular_acceleration(0.0, 3.0, 0.0), 100.0, 1.0e-14);
  // In motion the same torques brake it.
  EXPECT_RELATIVE(rotor.angular_acceleration(1.0, 1.9, 0.0), -10.0, 1.0e-13);
  EXPECT_RELATIVE(rotor.angular_acceleration(1.0, 0.0, 0.5), -250.0, 1.0e-14);
}

/// A check valve opens where the shutoff pressure reaches the static pressure:
/// a (omega/omega_d)^2 = Delta p_s / (rho g_0 H_d). A pump with a hump begins
/// to deliver at a finite flow, so the load jumps up there. A turbine that is
/// strong enough for the closed valve and too weak for the open one leaves the
/// shaft hanging at that speed.
TEST(TurbopumpRotorTests, AShaftHangsWhereACheckValveOpens)
{
  const PumpCharacteristic<double> hump {
    PumpCharacteristic<double>::generic_centrifugal()};
  const Pump<double> pump {fuel_pump, hump};
  constexpr double static_share {0.6};
  const DischargeLine<double> line {
    line_through_the_design_point(static_share)};
  const double opening {fuel_pump.speed *
    std::sqrt(static_share / hump.head_coefficients()[0])};
  const auto load = [&](const double speed)
  {
    return pump.state(speed, pump.flow_through(speed, line), fuel_density)
      .torque;
  };
  const double shut {load(opening * (1.0 - 1.0e-9))};
  const double open {load(opening * (1.0 + 1.0e-9))};
  ASSERT_GT(open, 1.1 * shut);
  const double turbine_torque {(shut + open) / 2.0};
  EXPECT_RELATIVE(
    steady_speed(
      [&](const double speed) { return turbine_torque - load(speed); },
      100.0),
    opening,
    1.0e-14);
}

/// A pump that takes more torque at no flow than at its best flow can leave a
/// shaft two stable speeds. With n = omega/omega_d and a turbine torque of
/// 0.9 (2 - n) tau_d, the balance behind the shut check valve is
/// 1.8 n^2 = 0.9 (2 - n), so n = (sqrt(17) - 1) / 4. A rotor that starts from
/// rest stays there; one that comes from above delivers. The first bound
/// decides which of the two the search returns.
TEST(TurbopumpRotorTests, AShaftCanHaveTwoStableSpeeds)
{
  const Pump<double> pump {
    fuel_pump, PumpCharacteristic<double>{1.5, -1.5, 1.8}};
  const DischargeLine<double> line {
    fuel_density,
    pressure_rise_from_head(fuel_pump.head, fuel_density),
    0.0};
  const double design_torque {pump.design_torque(fuel_density)};
  const Rotor<double> rotor {8.8e-3, 0.0};
  const auto turbine_torque = [&](const double speed)
  {
    return 0.9 * design_torque * (2.0 - speed / fuel_pump.speed);
  };
  const auto load = [&](const double speed)
  {
    return pump.state(speed, pump.flow_through(speed, line), fuel_density)
      .torque;
  };
  const auto net_torque = [&](const double speed)
  {
    return turbine_torque(speed) - load(speed);
  };
  const auto acceleration = [&](const double speed)
  {
    return rotor.angular_acceleration(
      speed, turbine_torque(speed), load(speed));
  };
  const double idle {(std::sqrt(17.0) - 1.0) / 4.0 * fuel_pump.speed};
  EXPECT_RELATIVE(integrate(acceleration, 0.0, 8.0, 8000), idle, 1.0e-11);
  EXPECT_EQ(pump.flow_through(idle, line), 0.0);

  const double delivering {
    integrate(acceleration, 1.5 * fuel_pump.speed, 8.0, 8000)};
  EXPECT_GT(delivering, 1.2 * idle);
  EXPECT_GT(
    pump.flow_through(delivering, line), 0.8 * fuel_pump.volumetric_flow);

  EXPECT_RELATIVE(
    steady_speed(net_torque, 0.8 * fuel_pump.speed), idle, 1.0e-13);
  EXPECT_RELATIVE(
    steady_speed(net_torque, 2.0 * fuel_pump.speed), delivering, 1.0e-11);
}

TEST(TurbopumpRotorTests, AShaftThatHasNoSteadySpeedIsRefused)
{
  const auto constant = [](const double torque)
  {
    return [torque](const double) { return torque; };
  };
  EXPECT_THROW(steady_speed(constant(0.0), 1.0), std::invalid_argument);
  EXPECT_THROW(steady_speed(constant(-1.0), 1.0), std::invalid_argument);
  EXPECT_THROW(steady_speed(constant(nan_value), 1.0), std::invalid_argument);
  EXPECT_THROW(steady_speed(constant(1.0), 1.0), std::invalid_argument);
  // Balanced at rest: it does not start, though it would run at 50 rad/s. The
  // least torque at rest does start it.
  EXPECT_THROW(
    steady_speed([](const double w) { return w * (50.0 - w); }, 1.0),
    std::invalid_argument);
  EXPECT_EQ(steady_speed([](const double w) { return 0.5 - w; }, 1.0), 0.5);
  // A bound that is no bound is replaced, and one far too low is doubled.
  const auto falling = [](const double speed) { return 5000.0 - speed; };
  for (const double bound :
    {-3.0, 0.0, nan_value, infinity, 1.0e-9, 5000.0, 1.0e9})
  {
    EXPECT_RELATIVE(steady_speed(falling, bound), 5000.0, 1.0e-15);
  }
  // A turbine without gas does not start its rotor.
  EXPECT_THROW(
    expander_turbopump().steady_speed(
      {4.0e6, 215.0, 4.0e6}, {line_through_the_design_point(0.3)}),
    std::invalid_argument);

  for (const double bad : {0.0, -1.0, nan_value, infinity})
  {
    EXPECT_THROW((Rotor<double>{bad, 1.0}), std::invalid_argument);
    EXPECT_THROW(
      (Turbopump<double, 1>{
        expander_turbine(),
        {ShaftPump<double>{expander_turbopump().pumps()[0].pump, bad}},
        light_rotor}),
      std::invalid_argument);
  }
  for (const double drag : {-1.0, nan_value, infinity})
  {
    EXPECT_THROW((Rotor<double>{0.01, drag}), std::invalid_argument);
  }
}

/// An input that is not a number must not come out as a plausible state. The
/// comparisons that clamp a flow, a pressure ratio or a rotor at rest are the
/// places where it could.
TEST(TurbopumpRotorTests, WhatIsNotANumberStaysVisible)
{
  const Turbine<double> turbine {expander_turbine()};
  for (const TurbineSupply<double>& supply : {
    TurbineSupply<double>{nan_value, 215.0, 4.0e6},
    TurbineSupply<double>{5.6e6, nan_value, 4.0e6},
    TurbineSupply<double>{5.6e6, 215.0, nan_value}})
  {
    const TurbineState<double> state {turbine.state(3000.0, supply)};
    EXPECT_TRUE(std::isnan(state.mass_flow));
    EXPECT_TRUE(std::isnan(state.torque));
    EXPECT_TRUE(std::isnan(state.power));
    EXPECT_TRUE(std::isnan(state.exit_temperature));
    EXPECT_TRUE(std::isnan(turbine.runaway_speed(supply)));
    EXPECT_THROW(
      expander_turbopump().steady_speed(
        supply, {line_through_the_design_point(0.3)}),
      std::invalid_argument);
  }
  EXPECT_TRUE(std::isnan(turbine.state(nan_value, expander_supply).torque));

  const Pump<double> pump {
    fuel_pump, PumpCharacteristic<double>::generic_centrifugal()};
  const DischargeLine<double> line {line_through_the_design_point(0.3)};
  DischargeLine<double> bad_line {line};
  bad_line.static_pressure_rise = nan_value;
  EXPECT_TRUE(std::isnan(pump.flow_through(3000.0, bad_line)));
  bad_line = line;
  bad_line.density = nan_value;
  EXPECT_TRUE(std::isnan(pump.flow_through(3000.0, bad_line)));
  bad_line = line;
  bad_line.resistance = nan_value;
  EXPECT_TRUE(std::isnan(pump.flow_through(3000.0, bad_line)));
  EXPECT_TRUE(std::isnan(pump.flow_through(nan_value, line)));
  EXPECT_TRUE(std::isnan(pump.state(3000.0, nan_value, 70.0).torque));
  EXPECT_TRUE(std::isnan(pump.state(nan_value, 0.04, 70.0).head));

  EXPECT_TRUE(
    std::isnan(light_rotor.angular_acceleration(0.0, nan_value, 0.0)));
  EXPECT_TRUE(
    std::isnan(light_rotor.angular_acceleration(0.0, 5.0, nan_value)));
  // The valve is shut at rest and the rotor starts, but at speed the flow, and
  // with it the torque, is not a number: there is no steady speed to report.
  EXPECT_THROW(
    expander_turbopump().steady_speed(expander_supply, {bad_line}),
    std::invalid_argument);
}

/// A disk on an elastic shaft, released off its axis, crosses the axis after a
/// quarter of its period: x'' = -(k/m) x.
struct Oscillation
{
  double displacement;
  double velocity;

  Oscillation add_scaled(const double factor, const Oscillation& rate) const
  {
    return Oscillation{
      displacement + factor * rate.displacement,
      velocity + factor * rate.velocity};
  }
};

TEST(TurbopumpRotorTests, TheCriticalSpeedIsTheFrequencyOfTheShaft)
{
  constexpr double stiffness {3.0e7};
  constexpr double mass {4.0};
  const double quarter {
    pi / 2.0 / critical_speed(stiffness, mass)};
  Oscillation x {1.0e-3, 0.0};
  constexpr int steps {400};
  for (int i {0}; i < steps; ++i)
  {
    x = runge_kutta_4_step_state(
      [](const double, const Oscillation& y)
      {
        return Oscillation{y.velocity, -stiffness / mass * y.displacement};
      },
      0.0,
      x,
      quarter / steps);
  }
  EXPECT_NEAR(x.displacement, 0.0, 1.0e-12);
  EXPECT_LT(x.velocity, 0.0);
}

/// The whirl of an unbalanced disk is omega^2 / |omega_c^2 - omega^2| times its
/// eccentricity. The margin of 20 percent holds it below 3.3.
TEST(TurbopumpRotorTests, TheMarginBoundsTheWhirl)
{
  constexpr double critical {5000.0};
  int clear {0};
  for (int i {0}; i <= 400; ++i)
  {
    const double speed {25.0 * i};
    const double whirl {
      speed * speed / std::abs(critical * critical - speed * speed)};
    if (is_clear_of_critical_speed(speed, critical))
    {
      EXPECT_LT(whirl, 1.44 / 0.44 + 1.0e-12);
      ++clear;
    }
    else
    {
      EXPECT_GT(whirl, 0.64 / 0.36);
    }
  }
  // 0 to 4000 and 6000 to 10000 in steps of 25.
  EXPECT_EQ(clear, 161 + 161);
}

/// The same machine in single precision.
TEST(TurbopumpRotorTests, SinglePrecisionFindsTheSameSpeed)
{
  const auto stage = TurbineStage<float>::impulse(
    static_cast<float>(18.0 * degree), 0.45f, 0.97f, 0.84f);
  const WorkingGas<float> gas {4124.2f, 1.4f};
  const TurbineSupply<float> supply {5.6e6f, 215.0f, 4.0e6f};
  const Turbopump<float, 1> machine {
    Turbine<float>{
      gas,
      stage,
      2,
      0.075f,
      turbine_nozzle_area(gas, stage, 2, 2.75f, supply),
      0.92f},
    {ShaftPump<float>{
      Pump<float>{
        PumpDesignPoint<float>{3000.0f, 0.04f, 5000.0f, 0.6f},
        PumpCharacteristic<float>::generic_centrifugal()},
      1.0f}},
    Rotor<float>{8.8e-3f, 2.3f}};
  const DischargeLine<double> line {line_through_the_design_point(0.4)};
  EXPECT_RELATIVE(
    static_cast<double>(machine.steady_speed(
      supply,
      {DischargeLine<float>{
        static_cast<float>(line.density),
        static_cast<float>(line.static_pressure_rise),
        static_cast<float>(line.resistance)}})),
    expander_turbopump().steady_speed(expander_supply, {line}),
    1.0e-5);
}

} // namespace LiquidRocketEngineTurbopump
} // namespace GoogleUnitTests
