//------------------------------------------------------------------------------
/// \file CombustionStability_tests.cpp
/// \brief Chamber acoustics and combustion instability against the equations
///   they are derived from.
///
/// Derivation: documents/derivations/CombustionStability.md. The Rust twin is
/// tested with tables from SciPy and NumPy, difference schemes and records of
/// the linear equations. The routes here are others:
///
/// - Bessel: the power series; sums over all roots of J_m', which fail if one
///   is missed;
/// - modes: Weyl's count of the modes of a cavity, Rayleigh's quotient;
/// - nozzle: the linearized equations in their conservative form, for mass flow
///   and total enthalpy, by the implicit midpoint rule in distance;
/// - growth: the exact mode of a chamber with a flow, by a power series through
///   the burning zone, at a complex frequency;
/// - time lag: the lag that solves the integral it is defined by;
/// - absorbers: a cavity as a ladder of masses and springs, a duct that ends in
///   a resonator, the work of a jet;
/// - chug: a chamber that is not linearized;
/// - roots: all of them, from Newton's method on a grid.
//------------------------------------------------------------------------------
#include "Propulsion/LiquidRocketEngine/CombustionStability/Absorber.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/AcousticModes.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/Bessel.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/Chug.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/DelayCharacteristic.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/DelayIntegration.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/NozzleAdmittance.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/Screech.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace Propulsion::LiquidRocketEngine::CombustionStability;

using Propulsion::LiquidRocketEngine::ThrustChamber::IncompressibleLiquid;
using Propulsion::LiquidRocketEngine::ThrustChamber::
  subsonic_mach_at_area_ratio;
using Propulsion::SolidRocketMotor::CombustionProducts;

namespace GoogleUnitTests
{
namespace LiquidRocketEngineCombustionStability
{

using Complex = std::complex<double>;

constexpr double pi {std::numbers::pi};
constexpr double degree {pi / 180.0};
constexpr double nan_value {std::numeric_limits<double>::quiet_NaN()};
constexpr double infinity {std::numeric_limits<double>::infinity()};
constexpr Complex i_unit {0.0, 1.0};

#define EXPECT_RELATIVE(computed, expected, tolerance) \
  EXPECT_NEAR(computed, expected, (tolerance) * std::abs(expected))

/// Simpson's rule.
double integral(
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

/// The root of a function of a complex variable near a guess, by the secant
/// method.
Complex secant_root(
  const std::function<Complex(Complex)>& f,
  const Complex guess)
{
  Complex before {guess};
  Complex now {guess * (1.0 + 1.0e-4) + 1.0e-6 * i_unit * std::abs(guess)};
  Complex f_before {f(before)};
  for (int i {0}; i < 60; ++i)
  {
    const Complex f_now {f(now)};
    if (f_now == f_before)
    {
      break;
    }
    const Complex next {now - f_now * (now - before) / (f_now - f_before)};
    before = now;
    f_before = f_now;
    now = next;
    if (std::abs(now - before) <= 1.0e-15 * std::abs(now))
    {
      break;
    }
  }
  return now;
}

/// Numbers from the minimal standard generator, the same on every machine.
class Draw
{
  public:

    explicit Draw(const unsigned int seed):
      engine_{seed}
    {}

    double between(const double low, const double high)
    {
      return low + (high - low) * (static_cast<double>(engine_()) /
        static_cast<double>(std::minstd_rand::max()));
    }

  private:

    std::minstd_rand engine_;
};

//------------------------------------------------------------------------------
// Bessel functions
//------------------------------------------------------------------------------

struct PowerSeries
{
  double value;
  double derivative;
  double rounding; ///< of the largest term, for the alternating sum
};

/// J_m(x) as sum of (-1)^k (x/2)^(2k + m) / (k! (m + k)!), and its derivative.
PowerSeries power_series(const int order, const double x)
{
  const long double half {static_cast<long double>(x) / 2.0L};
  long double term {1.0L};
  for (int k {1}; k <= order; ++k)
  {
    term *= half / k;
  }
  long double value {0.0L};
  long double derivative {0.0L};
  long double largest {0.0L};
  for (int k {0}; k < 80; ++k)
  {
    value += term;
    largest = std::max(largest, std::abs(term) *
      std::max(1.0L, (2 * k + order) / static_cast<long double>(x)));
    derivative += term * (2 * k + order) / static_cast<long double>(x);
    term *= -half * half / ((k + 1.0L) * (order + k + 1.0L));
  }
  return {
    static_cast<double>(value),
    static_cast<double>(derivative),
    static_cast<double>(largest) *
      std::numeric_limits<double>::epsilon()};
}

TEST(CombustionStabilityTests, BesselFunctionsAreTheirPowerSeries)
{
  for (const int order : {0, 1, 2, 3, 6, 11, 30})
  {
    for (const double x : {0.01, 0.8, 1.9, 4.4, 7.9, 10.0})
    {
      const PowerSeries series {power_series(order, x)};
      const std::size_t m {static_cast<std::size_t>(order)};
      const double tolerance {1.0e-15 + 4.0 * series.rounding};
      EXPECT_NEAR(bessel_j(m, x), series.value, tolerance)
        << order << " " << x;
      EXPECT_NEAR(bessel_j_derivative(m, x), series.derivative, tolerance)
        << order << " " << x;
    }
  }
}

TEST(CombustionStabilityTests, SquaresOfTheBesselFunctionsAddUpToOne)
{
  // |e^(i x sin t)| = 1, by Parseval: J_0^2 + 2 sum of J_m^2 = 1. This holds
  // also where the power series has lost its digits.
  for (const double x : {0.0, 3.0, 25.0, 90.0, 400.0})
  {
    double sum {bessel_j(0, x) * bessel_j(0, x)};
    for (std::size_t m {1}; m < static_cast<std::size_t>(x) + 60; ++m)
    {
      sum += 2.0 * bessel_j(m, x) * bessel_j(m, x);
    }
    EXPECT_NEAR(sum, 1.0, 1.0e-13) << x;
  }
  EXPECT_TRUE(std::isnan(bessel_j(1, 1.0e7)));
  EXPECT_TRUE(std::isnan(bessel_j(1, -infinity)));
  EXPECT_TRUE(std::isnan(bessel_j_derivative(1, nan_value)));
}

TEST(CombustionStabilityTests, NoRootOfTheDerivativeIsMissedOrCountedTwice)
{
  // J_m'(x) = c x^(m - 1) times the product of 1 - x^2 / alpha^2. The term in
  // x^2 of the power series gives sum of alpha^-2 = (m + 2) / (4 m (m + 1)),
  // and 1/8 for J_0' = -J_1. Far roots are (n + m/2 - 3/4) pi, n from 1, so
  // what 60 roots leave out is an integral.
  for (const std::size_t m : {0u, 1u, 2u, 3u, 7u, 12u})
  {
    const double order {static_cast<double>(m)};
    const std::size_t first {m == 0 ? 1u : 0u};
    double sum {0.0};
    for (std::size_t n {first}; n < first + 60; ++n)
    {
      const double root {stationary_point<double>(m, n)};
      EXPECT_NEAR(bessel_j_derivative(m, root), 0.0, 3.0e-15);
      sum += 1.0 / (root * root);
    }
    const double beyond {1.0 / (pi * pi *
      (60.5 + order / 2.0 - 0.75 + (m == 0 ? 1.0 : 0.0)))};
    const double expected {m == 0 ? 0.125 :
      (order + 2.0) / (4.0 * order * (order + 1.0))};
    // The root that would be left out at the far end is worth 2.6e-5.
    EXPECT_NEAR(sum + beyond, expected, 2.0e-6) << m;
  }
  EXPECT_EQ(stationary_point<double>(0, 0), 0.0);
  EXPECT_LT(stationary_point<double>(100, 100), 462.0);
  EXPECT_THROW(stationary_point<double>(101, 0), std::invalid_argument);
  EXPECT_THROW(stationary_point<double>(0, 101), std::invalid_argument);
}

//------------------------------------------------------------------------------
// Acoustic modes
//------------------------------------------------------------------------------

TEST(CombustionStabilityTests, TheModesAreAsManyAsWeylCounts)
{
  // Modes of a cavity with rigid walls below the wavenumber k:
  // V k^3 / (6 pi^2) + S k^2 / (16 pi) + O(k), S the area of the walls. Two
  // modes for every tangential one, cos m phi and sin m phi, and the uniform
  // one.
  const double radius {0.2};
  const double length {0.5};
  const double speed {1200.0};
  const CylindricalCavity<double> cavity {radius, length, speed};
  const double walls {2.0 * pi * radius * (length + radius)};
  for (const double k : {80.0, 120.0, 160.0})
  {
    const std::vector<CavityMode<double>> modes {
      cavity.modes_up_to(k * speed / (2.0 * pi))};
    double count {1.0};
    double last {0.0};
    for (const CavityMode<double>& mode : modes)
    {
      count += mode.mode().tangential > 0 ? 2.0 : 1.0;
      EXPECT_GE(mode.frequency(), last);
      last = mode.frequency();
    }
    const double expected {cavity.volume() * k * k * k / (6.0 * pi * pi) +
      walls * k * k / (16.0 * pi)};
    EXPECT_NEAR(count / expected, 1.0, 0.02) << k;
  }
  const CavityMode<double> tangential {
    cavity.mode(AcousticMode::FIRST_TANGENTIAL)};
  EXPECT_EQ(cavity.modes_up_to(0.0).size(), 0u);
  EXPECT_EQ(cavity.modes_up_to(-1.0).size(), 0u);
  // The limit itself belongs to the list: 1L and 1T.
  EXPECT_EQ(cavity.modes_up_to(tangential.frequency()).size(), 2u);
  EXPECT_THROW(cavity.modes_up_to(1.0e9), std::invalid_argument);
  EXPECT_THROW(cavity.modes_up_to(nan_value), std::invalid_argument);
}

TEST(CombustionStabilityTests, FrequenciesAreRayleighQuotientsOfTheShapes)
{
  // omega^2 / a^2 = integral of |grad P|^2 over integral of P^2, with the
  // gradient by differences. The same integrals give the averages.
  const double radius {0.17};
  const double length {0.41};
  const double speed {1310.0};
  const CylindricalCavity<double> cavity {radius, length, speed};
  for (const AcousticMode numbers : {
    AcousticMode{1, 0, 0}, AcousticMode{0, 1, 0}, AcousticMode{2, 2, 1},
    AcousticMode{1, 0, 2}, AcousticMode{3, 4, 0}})
  {
    const CavityMode<double> mode {cavity.mode(numbers)};
    const double m {static_cast<double>(numbers.tangential)};
    const double h {1.0e-5};
    // P is a product, so the volume integrals are products too. Azimuth and
    // axis: at a radius where J is not small.
    const auto radial = [&](const double r)
    {
      return mode.pressure_shape(r, 0.0, 0.0);
    };
    const auto axial = [&](const double x)
    {
      return mode.pressure_shape(radius, 0.0, x) / radial(radius);
    };
    const auto slope = [h](const auto& f, const double at)
    {
      return (f(at + h) - f(at - h)) / (2.0 * h);
    };
    const double radial_square {integral(
      [&](const double r) { return radial(r) * radial(r) * r; },
      0.0, radius, 200)};
    // cos^2 and sin^2 of m phi have the same mean.
    const double radial_energy {integral(
      [&](const double r)
      {
        const double turning {r == 0.0 ?
          (m == 1.0 ? slope(radial, 0.0) : 0.0) : m * radial(r) / r};
        return (slope(radial, r) * slope(radial, r) + turning * turning) * r;
      },
      0.0, radius, 200)};
    const double axial_square {integral(
      [&](const double x) { return axial(x) * axial(x); }, 0.0, length, 200)};
    const double axial_energy {integral(
      [&](const double x) { return slope(axial, x) * slope(axial, x); },
      0.0, length, 200)};
    const double transverse_square {radial_energy / radial_square};
    const double axial_wave_square {axial_energy / axial_square};
    EXPECT_RELATIVE(
      mode.angular_frequency(),
      speed * std::sqrt(transverse_square + axial_wave_square),
      1.0e-7);
    EXPECT_NEAR(
      mode.axial_fraction(),
      axial_wave_square / (axial_wave_square + transverse_square),
      1.0e-7);
    EXPECT_RELATIVE(mode.axial_mean_square(), axial_square / length, 1.0e-9);
    EXPECT_RELATIVE(
      mode.radial_mean_square(),
      2.0 * radial_square / (radius * radius),
      1.0e-7);
    EXPECT_RELATIVE(
      mode.wall_weight(),
      radial(radius) * radial(radius) * radius * radius /
        (2.0 * radial_square),
      1.0e-7);
    // Rigid walls.
    EXPECT_NEAR(slope(radial, radius), 0.0, 1.0e-6);
    EXPECT_NEAR(slope(axial, length), 0.0, 1.0e-6);
    // The azimuth: m nodal diameters.
    if (m > 0.0)
    {
      EXPECT_NEAR(
        mode.pressure_shape(radius, pi / (2.0 * m), 0.0), 0.0, 1.0e-15);
    }
    EXPECT_EQ(mode.mode().is_transverse(), m > 0.0 || numbers.radial > 0);
  }
}

TEST(CombustionStabilityTests, CavitiesTakeTheVolumeOfTheirChamber)
{
  const ChamberGeometry<double> geometry {0.02, 3.0, 30.0 * degree, 0.25};
  const CylindricalCavity<double> cavity {
    CylindricalCavity<double>::of_equal_volume(geometry, 1200.0)};
  EXPECT_RELATIVE(cavity.volume(), geometry.volume(), 1.0e-14);
  EXPECT_RELATIVE(cavity.cross_section(), 0.06, 1.0e-14);
  for (const double bad : {0.0, -1.0, nan_value, infinity})
  {
    EXPECT_THROW(
      CylindricalCavity<double>(bad, 1.0, 1.0), std::invalid_argument);
    EXPECT_THROW(
      CylindricalCavity<double>(1.0, bad, 1.0), std::invalid_argument);
    EXPECT_THROW(
      CylindricalCavity<double>(1.0, 1.0, bad), std::invalid_argument);
  }
  EXPECT_THROW(cavity.mode(AcousticMode{101, 0, 0}), std::invalid_argument);
  EXPECT_NO_THROW(cavity.mode(AcousticMode{100, 0, 0}));
  // The uniform mode has no wall weight above one and no axial wave.
  const CavityMode<double> uniform {cavity.mode(AcousticMode{0, 0, 0})};
  EXPECT_EQ(uniform.frequency(), 0.0);
  EXPECT_EQ(uniform.axial_fraction(), 0.0);
  EXPECT_EQ(uniform.radial_mean_square(), 1.0);
}

//------------------------------------------------------------------------------
// The nozzle as an end condition
//------------------------------------------------------------------------------

/// A cone with a rounded throat, once more and in terms of distance.
struct Contour
{
  double gamma;
  double entrance_radius;
  double throat_radius;
  double half_angle;
  double curvature;

  ConvergentNozzle<double> nozzle() const
  {
    return ConvergentNozzle<double> {
      gamma, entrance_radius, throat_radius, half_angle, curvature};
  }

  double arc() const
  {
    return curvature * std::sin(half_angle);
  }

  double length() const
  {
    // The sharp cone, longer by the rounding.
    return (entrance_radius - throat_radius) / std::tan(half_angle) +
      curvature * std::tan(half_angle / 2.0);
  }

  double radius(const double z) const
  {
    return z < arc() ?
      throat_radius + curvature -
        std::sqrt(curvature * curvature - z * z) :
      entrance_radius - (length() - z) * std::tan(half_angle);
  }
};

/// Y of a nozzle for s = growth rate + i omega in units of the speed of sound
/// at the entrance, from the conservation laws themselves. With the relative
/// disturbance f of the mass flow and the disturbance h of the total enthalpy,
///
///   d f/dx = -s P / U,   d h/dx = -s U nu,
///   f = P + nu,          h = C^2 P + U^2 nu,
///
/// integrated from the throat, where h = C^2 f, by the implicit midpoint rule
/// with `steps` steps over the arc and as many over the cone. The rule never
/// asks for the throat itself. Nothing here comes from the note's equation for
/// nu / P.
Complex admittance_by_midpoints(
  const Contour& contour,
  const Complex s,
  const int steps)
{
  const double total_at_entrance {1.0 + (contour.gamma - 1.0) / 2.0 *
    std::pow(subsonic_mach_at_area_ratio(
      std::pow(contour.entrance_radius / contour.throat_radius, 2.0),
      contour.gamma), 2.0)};
  const double throat_sound_square {
    total_at_entrance / ((contour.gamma + 1.0) / 2.0)};
  Complex f {1.0};
  Complex h {throat_sound_square};
  double velocity {0.0};
  double sound_square {0.0};
  for (const auto& [from, to] : {
    std::pair{0.0, contour.arc()},
    std::pair{contour.arc(), contour.length()}})
  {
    const double width {(to - from) / steps};
    for (int i {0}; i < steps; ++i)
    {
      const double z {from + (i + 0.5) * width};
      const double ratio {contour.radius(z) / contour.throat_radius};
      const double mach {
        subsonic_mach_at_area_ratio(ratio * ratio, contour.gamma)};
      sound_square = total_at_entrance /
        (1.0 + (contour.gamma - 1.0) / 2.0 * mach * mach);
      velocity = mach * std::sqrt(sound_square);
      const double gap {sound_square - velocity * velocity};
      // z runs upstream, so df/dz = s P / U with P = (h - U^2 f) / gap, and
      // dh/dz = s U nu with nu = (C^2 f - h) / gap.
      const Complex a {-s * velocity / gap};
      const Complex b {s / (velocity * gap)};
      const Complex c {s * velocity * sound_square / gap};
      const Complex d {-s * velocity / gap};
      // The state in the middle solves (1 - width / 2 A) y_m = y.
      const double half {width / 2.0};
      const Complex determinant {
        (1.0 - half * a) * (1.0 - half * d) - half * half * b * c};
      const Complex f_m {((1.0 - half * d) * f + half * b * h) / determinant};
      const Complex h_m {((1.0 - half * a) * h + half * c * f) / determinant};
      f = 2.0 * f_m - f;
      h = 2.0 * h_m - h;
    }
  }
  const double mach {subsonic_mach_at_area_ratio(
    std::pow(contour.entrance_radius / contour.throat_radius, 2.0),
    contour.gamma)};
  // Units of a: C = 1 and U = M at the entrance.
  const Complex pressure {(h - mach * mach * f) / (1.0 - mach * mach)};
  const Complex relative_velocity {(f - h) / (1.0 - mach * mach)};
  return mach * relative_velocity / pressure;
}

/// Richardson's extrapolation of a rule of second order.
Complex exact_admittance(const Contour& contour, const Complex s)
{
  const Complex coarse {admittance_by_midpoints(contour, s, 1500)};
  const Complex fine {admittance_by_midpoints(contour, s, 3000)};
  return fine + (fine - coarse) / 3.0;
}

const std::vector<Contour> contours {
  {1.2, 0.2, 0.1, 30.0 * degree, 0.1},
  {1.1355, 0.1831, 0.1158, 30.0 * degree, 0.1737},
  {1.25, 0.54, 0.1, 45.0 * degree, 0.2},
  {1.4, 0.12, 0.1, 20.0 * degree, 0.05},
  {1.15, 0.3, 0.1, 60.0 * degree, 0.03}};

TEST(CombustionStabilityTests, NozzleAdmittancesFollowFromTheConservationLaws)
{
  for (const Contour& contour : contours)
  {
    const ConvergentNozzle<double> nozzle {contour.nozzle()};
    EXPECT_RELATIVE(nozzle.length(), contour.length(), 1.0e-14);
    for (const double turn : {0.2, 0.9, 2.1, 4.5})
    {
      const double k {turn / contour.length()};
      const Complex expected {exact_admittance(contour, k * i_unit)};
      // The speed of sound only turns the wavenumber into a frequency.
      const NozzleEnd<double> end {
        nozzle.end_condition(1250.0 * k, 1250.0)};
      EXPECT_NEAR(std::abs(end.admittance - expected), 0.0, 2.0e-7)
        << contour.gamma << " " << turn;
      // artanh Y is attenuation + i phase.
      const Complex both {end.attenuation(), end.reflection_phase()};
      EXPECT_NEAR(std::abs(std::tanh(both) - end.admittance), 0.0, 1.0e-13);
    }
  }
}

TEST(CombustionStabilityTests, EveryStandingWaveIsFoundAndNoOther)
{
  // A wave that returns to the face in phase: e^(2 i k L) (1 + Y) / (1 - Y) is
  // real and positive. This has no half turns to count. All frequencies at
  // which it holds come from a scan, and the half waves of each from the turns
  // made since rest. In the last two nozzles the echo vanishes
  // at some place inside, and a phase that is followed along the nozzle, not in
  // the frequency, loses half a turn there.
  struct Case
  {
    Contour contour;
    double cylinder;
  };
  for (const Case& c : {
    Case{contours[0], 1.5},
    Case{contours[1], 0.32},
    Case{contours[1], 1.4},
    Case{{1.2083, 0.1888, 0.1, 56.1 * degree, 0.0058}, 0.14},
    Case{{1.66, 0.186, 0.1, 25.6 * degree, 0.0097}, 0.5}})
  {
    const ConvergentNozzle<double> nozzle {c.contour.nozzle()};
    const auto turned = [&](const double omega)
    {
      const Complex y {nozzle.end_condition(omega, 1.0).admittance};
      return std::exp(2.0 * i_unit * omega * c.cylinder) *
        (1.0 + y) * std::conj(1.0 - y);
    };
    std::vector<double> expected {};
    std::vector<double> half_waves {};
    const double step {0.06 / (c.cylinder + nozzle.length())};
    Complex before {turned(step)};
    double last {before.imag()};
    double angle {std::arg(before)};
    for (int i {2}; expected.size() < 4 && i < 400; ++i)
    {
      const Complex now {turned(i * step)};
      angle += std::arg(now / before);
      before = now;
      if (now.real() > 0.0 && (now.imag() > 0.0) != (last > 0.0))
      {
        double low {(i - 1) * step};
        double high {i * step};
        for (int k {0}; k < 50; ++k)
        {
          const double middle {(low + high) / 2.0};
          ((turned(middle).imag() > 0.0) == (last > 0.0) ? low : high) = middle;
        }
        if (nozzle.end_condition(low, 1.0).attenuation() <= 1.0)
        {
          expected.push_back(low);
          half_waves.push_back(std::round(angle / (2.0 * pi)));
        }
      }
      last = now.imag();
    }
    std::vector<double> found {};
    for (std::size_t q {1}; q <= 7 && found.size() < 4; ++q)
    {
      try
      {
        const LongitudinalEnd<double> end {
          nozzle.longitudinal_end(c.cylinder, 1.0, q)};
        found.push_back(end.angular_frequency);
        ASSERT_LE(found.size(), expected.size()) << c.contour.gamma;
        EXPECT_EQ(half_waves[found.size() - 1], static_cast<double>(q));
        EXPECT_RELATIVE(
          end.acoustic_length * end.angular_frequency,
          static_cast<double>(q) * pi,
          1.0e-14);
      }
      catch (const std::invalid_argument&)
      {
      }
    }
    ASSERT_EQ(found.size(), expected.size()) << c.contour.gamma;
    EXPECT_GE(found.size(), 1u);
    for (std::size_t i {0}; i < found.size(); ++i)
    {
      EXPECT_RELATIVE(found[i], expected[i], 1.0e-12) << i;
    }
  }
}

TEST(CombustionStabilityTests, ASteadyDisturbanceSeesTheCompactNozzle)
{
  for (const Contour& contour : contours)
  {
    const ConvergentNozzle<double> nozzle {contour.nozzle()};
    const NozzleEnd<double> end {nozzle.end_condition(0.0, 900.0)};
    EXPECT_RELATIVE(
      end.admittance.real(),
      compact_nozzle_admittance(nozzle.entrance_mach(), contour.gamma),
      1.0e-14);
    EXPECT_EQ(end.admittance.imag(), 0.0);
    EXPECT_EQ(end.reflection_phase(), 0.0);
    // The same from two steady states of the chamber: the entrance velocity
    // follows the speed of sound, a ~ p^((gamma - 1) / (2 gamma)).
    const double rise {1.0e-6};
    const double velocity_change {nozzle.entrance_mach() * (std::pow(
      1.0 + rise, (contour.gamma - 1.0) / (2.0 * contour.gamma)) - 1.0)};
    EXPECT_RELATIVE(
      end.admittance.real(),
      velocity_change / (rise / contour.gamma),
      1.0e-6);
  }
}

TEST(CombustionStabilityTests, ImpossibleNozzlesAndFrequenciesAreRefused)
{
  const auto nozzle = [](const double gamma, const double entrance,
    const double throat, const double angle, const double curvature)
  {
    return ConvergentNozzle<double> {
      gamma, entrance, throat, angle, curvature};
  };
  EXPECT_THROW(nozzle(1.0, 0.2, 0.1, 0.5, 0.1), std::invalid_argument);
  EXPECT_THROW(nozzle(1.2, 0.2, 0.1, 30.0, 0.1), std::invalid_argument);
  EXPECT_THROW(nozzle(1.2, 0.1, 0.1, 0.5, 0.1), std::invalid_argument);
  EXPECT_THROW(nozzle(1.2, 0.2, 0.1, 1.5, 0.2), std::invalid_argument);
  for (const double bad : {0.0, -0.1, nan_value})
  {
    EXPECT_THROW(nozzle(1.2, bad, 0.1, 0.5, 0.1), std::invalid_argument);
    EXPECT_THROW(nozzle(1.2, 0.2, bad, 0.5, 0.1), std::invalid_argument);
    EXPECT_THROW(nozzle(1.2, 0.2, 0.1, bad, 0.1), std::invalid_argument);
    EXPECT_THROW(nozzle(1.2, 0.2, 0.1, 0.5, bad), std::invalid_argument);
  }
  const ConvergentNozzle<double> good {contours[0].nozzle()};
  EXPECT_THROW(good.end_condition(-1.0, 1000.0), std::invalid_argument);
  EXPECT_THROW(good.end_condition(1.0e9, 1000.0), std::invalid_argument);
  EXPECT_THROW(good.end_condition(nan_value, 1000.0), std::invalid_argument);
  EXPECT_THROW(good.end_condition(1.0, 0.0), std::invalid_argument);
  EXPECT_THROW(good.longitudinal_end(1.0, 1200.0, 0), std::invalid_argument);
  EXPECT_THROW(good.longitudinal_end(0.0, 1200.0, 1), std::invalid_argument);
  EXPECT_THROW(good.longitudinal_end(1.1, 1200.0, 6), std::invalid_argument);
  // A sharp throat is a chamber geometry, a rounded one a nozzle.
  const ChamberGeometry<double> geometry {
    pi * 0.01, 4.0, 30.0 * degree, 0.4};
  EXPECT_RELATIVE(
    ConvergentNozzle<double>::of_chamber(geometry, 1.2, 0.1).length(),
    good.length(),
    1.0e-14);
}

//------------------------------------------------------------------------------
// Growth of a mode in a flow with combustion
//------------------------------------------------------------------------------

/// The flow and the mode, lengths over the length of the chamber and speeds
/// over the speed of sound.
struct ReactingChamber
{
  double mach;
  double gamma;
  double burning_length; ///< 1 unless the mode is longitudinal
  double transverse_wavenumber;
  double interaction_index;
  double lag;
};

/// u / P at the end of the chamber for the complex frequency s, from the
/// equations of the note, section 4.1, without its expansion in the Mach
/// number. In the burning zone the mean velocity is U x, and
///
///   s p + U x p' + gamma U p + u' - k^2 g = gamma U R p,
///   s u + U x u' + 2 U u + p' = 0,      s g + U x g' + U g + p = 0
///
/// with the transverse velocity grad(J_m cos m phi) g. Power series in x solve
/// this term by term, up to x = 1 / U. Behind the zone p +- u ride on the flow
/// with the speeds U_e +- 1.
Complex exit_velocity_over_pressure(
  const ReactingChamber& chamber,
  const Complex s)
{
  const double slope {chamber.mach / chamber.burning_length};
  const double k2 {
    chamber.transverse_wavenumber * chamber.transverse_wavenumber};
  const Complex response {
    chamber.interaction_index * (1.0 - std::exp(-s * chamber.lag))};
  Complex p {1.0};
  Complex u {0.0};
  Complex pressure {0.0};
  Complex velocity {0.0};
  double power {1.0};
  for (int n {0}; n < 200; ++n)
  {
    pressure += p * power;
    velocity += u * power;
    const Complex g {-p / (s + slope * (n + 1.0))};
    const Complex next_u {(k2 * g - (s + slope * n +
      chamber.gamma * slope * (1.0 - response)) * p) / (n + 1.0)};
    const Complex next_p {-(s + slope * (n + 2.0)) * u / (n + 1.0)};
    p = next_p;
    u = next_u;
    power *= chamber.burning_length;
  }
  const double rest {1.0 - chamber.burning_length};
  const Complex forward {(pressure + velocity) *
    std::exp(-s * rest / (chamber.mach + 1.0))};
  const Complex backward {(pressure - velocity) *
    std::exp(-s * rest / (chamber.mach - 1.0))};
  return (forward - backward) / (forward + backward);
}

/// The complex frequency at which the chamber meets this admittance.
Complex exact_mode(
  const ReactingChamber& chamber,
  const std::function<Complex(Complex)>& admittance,
  const Complex guess)
{
  return secant_root(
    [&](const Complex s)
    {
      return exit_velocity_over_pressure(chamber, s) - admittance(s);
    },
    guess);
}

TEST(CombustionStabilityTests, GrowthRatesAreTheLimitOfTheFlowEquations)
{
  struct Case
  {
    std::size_t half_waves;
    std::size_t diameters;
    std::size_t circles;
    double burning_length;
    double interaction_index;
    double lag_in_periods;
    Complex admittance_over_mach;
  };
  const double gamma {1.2};
  const double radius {0.45};
  for (const Case& c : {
    Case{1, 0, 0, 1.0, 0.0, 0.5, 0.0},
    Case{1, 0, 0, 0.3, 0.0, 0.5, 0.0},
    Case{2, 0, 0, 0.45, 0.8, 0.3, Complex{0.1, 0.0}},
    Case{1, 0, 0, 0.1, 1.1, 0.5, Complex{0.4, 0.3}},
    Case{0, 1, 0, 1.0, 0.0, 0.5, 0.0},
    Case{0, 1, 0, 1.0, 1.3, 0.5, Complex{0.2, -0.2}},
    Case{0, 0, 1, 1.0, 0.7, 0.8, 0.0},
    Case{1, 1, 0, 1.0, 0.0, 0.5, 0.0},
    Case{2, 2, 0, 1.0, 1.2, 0.4, Complex{0.1, 0.1}}})
  {
    const CavityMode<double> mode {
      CylindricalCavity<double>{radius, 1.0, 1.0}.mode(
        AcousticMode{c.half_waves, c.diameters, c.circles})};
    const double omega {mode.angular_frequency()};
    const double lag {c.lag_in_periods * 2.0 * pi / omega};
    // (s - i omega_0) / M, exact and to first order.
    const auto both = [&](const double mach)
    {
      const Complex admittance {mach * c.admittance_over_mach};
      const Complex exact {exact_mode(
        ReactingChamber{mach, gamma, c.burning_length,
          mode.transverse_wavenumber(), c.interaction_index, lag},
        [=](const Complex) { return admittance; },
        i_unit * omega)};
      const ModalStability<double> stability {
        mode,
        ChamberFlow<double>{mach, gamma, c.burning_length},
        admittance};
      const Complex first {stability.first_order_change(
        CombustionResponse<double>{c.interaction_index, lag})};
      const Complex shift {
        i_unit * (stability.angular_frequency() - omega)};
      return std::pair{
        (exact - i_unit * omega) / mach, (first + shift) / mach};
    };
    const auto [exact, first] = both(2.0e-4);
    const auto [exact_near, first_near] = both(1.0e-4);
    const Complex limit {2.0 * exact_near - exact};
    const Complex library {2.0 * first_near - first};
    EXPECT_NEAR(std::abs(limit - library), 0.0, 3.0e-6 * std::abs(limit))
      << c.half_waves << c.diameters << c.circles << " " << limit << " "
      << library;
  }
}

TEST(CombustionStabilityTests, LongitudinalModesMeetTheirNozzle)
{
  // The chamber above joined to the nozzle at the same complex frequency. The
  // last chamber is the example of section 11. The note, section 4.5, promises 5 percent in the damping for contractions of
  // 2.5 and more, and M^2 or a little more in the frequency.
  struct Case
  {
    Contour contour;
    double cylinder;
    std::size_t half_waves;
    double growth; ///< from SciPy, see below
    double frequency;
  };
  for (const Case& c : {
    Case{{1.2, 0.135, 0.025, 45.0 * degree, 0.05}, 0.5, 1, -0.0585, 5.751},
    Case{{1.2, 0.2, 0.1, 30.0 * degree, 0.1}, 1.5, 1, -0.1270, 1.919},
    Case{{1.2, 0.2, 0.1, 30.0 * degree, 0.1}, 1.5, 3, -0.1910, 5.746},
    Case{{1.2, 0.2, 0.1, 30.0 * degree, 0.1}, 0.4, 1, -0.6303, 6.058},
    Case{{1.1355, 0.18306, 0.115776, 30.0 * degree, 0.173664}, 0.32105, 1,
      -1.3508, 7.2905}})
  {
    const double burning {0.1};
    const ConvergentNozzle<double> nozzle {c.contour.nozzle()};
    const ModalStability<double> mode {ModalStability<double>::longitudinal(
      c.cylinder, 1.0, burning, nozzle, c.half_waves)};
    const Complex estimate {-mode.damping_rate(), mode.angular_frequency()};
    const Complex exact {exact_mode(
      ReactingChamber{nozzle.entrance_mach(), c.contour.gamma,
        burning / c.cylinder, 0.0, 0.0, 0.0},
      [&](const Complex s)
      {
        return exact_admittance(c.contour, s / c.cylinder);
      },
      estimate * c.cylinder) / c.cylinder};
    // The first four are printed in the note. The last is from SciPy 1.18.1:
    // DOP853 at a relative tolerance of 1e-10 through nozzle and chamber.
    EXPECT_NEAR(exact.real() / c.growth, 1.0, 1.0e-3);
    EXPECT_NEAR(exact.imag() / c.frequency, 1.0, 3.0e-4);
    const double mach {nozzle.entrance_mach()};
    EXPECT_NEAR(estimate.real() / exact.real(), 1.0, 0.05);
    EXPECT_GT(estimate.imag() / exact.imag(), 1.0);
    EXPECT_LT(estimate.imag() / exact.imag(), 1.0 + 1.25 * mach * mach + 1e-3);
  }
}

TEST(CombustionStabilityTests, TheResponseIsThatOfALagSetByThePressure)
{
  // A parcel burns when the integral of 1 + n p'/p over its last tau(t) has
  // reached the steady lag. What was injected during d(t - tau) burns during
  // dt. The lag is found from the integral, without a linearization.
  const double index {0.9};
  const double steady_lag {0.7};
  const double omega {3.1};
  const double amplitude {1.0e-5};
  const auto progress = [&](const double t)
  {
    return t - index * amplitude * std::cos(omega * t) / omega;
  };
  const auto lag = [&](const double t)
  {
    double tau {steady_lag};
    for (int i {0}; i < 40; ++i)
    {
      tau += steady_lag - (progress(t) - progress(t - tau));
    }
    return tau;
  };
  // W'/W = -d tau/dt, resolved into the parts along sin and cos.
  const double h {1.0e-3};
  const auto burning = [&](const double t)
  {
    return -(lag(t + h) - lag(t - h)) / (2.0 * h);
  };
  const double period {2.0 * pi / omega};
  const Complex response {
    2.0 / period * integral(
      [&](const double t) { return burning(t) * std::sin(omega * t); },
      0.0, period, 200) / amplitude,
    2.0 / period * integral(
      [&](const double t) { return burning(t) * std::cos(omega * t); },
      0.0, period, 200) / amplitude};

  // The library's response R = (s_1 + D) / G for a mode of this frequency.
  const double radius {stationary_point<double>(1, 0) / omega};
  const ModalStability<double> mode {
    CylindricalCavity<double>{radius, 2.0, 1.0}.mode(
      AcousticMode::FIRST_TANGENTIAL),
    ChamberFlow<double>{0.1, 1.2, 0.3},
    0.0};
  const Complex change {mode.first_order_change(
    CombustionResponse<double>{index, steady_lag})};
  const Complex library {
    (change + mode.damping_rate()) / mode.driving_rate()};
  EXPECT_NEAR(std::abs(library - response), 0.0, 2.0e-5);
}

ModalStability<double> tangential_mode()
{
  return ModalStability<double> {
    CylindricalCavity<double>{0.18, 0.3, 1250.0}.mode(
      AcousticMode::FIRST_TANGENTIAL),
    ChamberFlow<double>{0.25, 1.2, 0.1},
    0.0};
}

TEST(CombustionStabilityTests, TheNeutralCurveBoundsTheUnstableResponses)
{
  // Rates of a mode over the plane of index and lag: the sign changes exactly
  // where the curve says. For a given lag the least neutral index is found by
  // a search along the curve, not by its formula for the minimum.
  const ModalStability<double> mode {tangential_mode()};
  const double omega {mode.angular_frequency()};
  double least {infinity};
  double lag_of_least {0.0};
  for (int i {-400}; i <= 400; ++i)
  {
    const NeutralResponse<double> neutral {
      mode.neutral_response(omega * (1.0 + 5.0e-4 * i), 0)};
    if (neutral.response.interaction_index < least)
    {
      least = neutral.response.interaction_index;
      lag_of_least = neutral.response.sensitive_lag;
    }
    if (i % 50 != 0)
    {
      continue;
    }
    // On the curve the mode rings at the frequency asked for.
    EXPECT_NEAR(
      std::abs(mode.characteristic(neutral.response).value(
        i_unit * neutral.angular_frequency)) / (omega * omega),
      0.0,
      1.0e-13);
    if (std::abs(i) > 250)
    {
      // So far off resonance the index is large enough for a second lag to
      // drive the mode as well.
      continue;
    }
    // Across the curve the sign of the growth changes.
    const auto root = [&](const double factor)
    {
      return mode.dominant_root(CombustionResponse<double>{
        factor * neutral.response.interaction_index,
        neutral.response.sensitive_lag});
    };
    EXPECT_NEAR(std::abs(root(1.0) - i_unit * neutral.angular_frequency), 0.0,
      1.0e-9 * omega) << i;
    EXPECT_LT(root(0.99).real(), 0.0);
    EXPECT_GT(root(1.01).real(), 0.0);
  }
  EXPECT_RELATIVE(mode.minimum_interaction_index(), least, 1.0e-12);
  EXPECT_RELATIVE(mode.most_sensitive_lag(), lag_of_least, 1.0e-12);
  // A lag longer by one period of the neutral oscillation is neutral as well.
  const NeutralResponse<double> first {mode.neutral_response(0.98 * omega, 0)};
  const NeutralResponse<double> third {mode.neutral_response(0.98 * omega, 2)};
  EXPECT_RELATIVE(
    third.response.sensitive_lag - first.response.sensitive_lag,
    2.0 * 2.0 * pi / (0.98 * omega),
    1.0e-13);
  EXPECT_EQ(
    third.response.interaction_index, first.response.interaction_index);
}

TEST(CombustionStabilityTests, ImpossibleFlowsAndResponsesAreRefused)
{
  const CylindricalCavity<double> cavity {0.18, 0.3, 1250.0};
  const CavityMode<double> mode {cavity.mode(AcousticMode::FIRST_TANGENTIAL)};
  const auto stability = [&](const double mach, const double gamma,
    const double burning, const Complex admittance)
  {
    return ModalStability<double> {
      mode, ChamberFlow<double>{mach, gamma, burning}, admittance};
  };
  EXPECT_NO_THROW(stability(0.2, 1.2, 0.3, 0.0));
  EXPECT_THROW(stability(0.0, 1.2, 0.1, 0.0), std::invalid_argument);
  EXPECT_THROW(stability(1.0, 1.2, 0.1, 0.0), std::invalid_argument);
  EXPECT_THROW(stability(0.2, 1.0, 0.1, 0.0), std::invalid_argument);
  EXPECT_THROW(stability(0.2, 1.2, -0.1, 0.0), std::invalid_argument);
  EXPECT_THROW(stability(0.2, 1.2, 0.31, 0.0), std::invalid_argument);
  EXPECT_THROW(stability(0.2, 1.2, 0.1, nan_value), std::invalid_argument);
  EXPECT_THROW(stability(0.2, 1.2, 0.1, -1.0), std::invalid_argument);
  EXPECT_THROW(
    stability(0.2, 1.2, 0.1, Complex{0.0, 9.0}), std::invalid_argument);
  EXPECT_THROW(
    ModalStability<double>(
      cavity.mode(AcousticMode{0, 0, 0}),
      ChamberFlow<double>{0.2, 1.2, 0.1},
      0.0),
    std::invalid_argument);
  const ModalStability<double> good {tangential_mode()};
  using Response = CombustionResponse<double>;
  EXPECT_THROW(good.dominant_root(Response{-0.1, 1e-4}), std::invalid_argument);
  EXPECT_THROW(good.dominant_root(Response{1.0, -1e-4}), std::invalid_argument);
  EXPECT_THROW(good.neutral_response(0.0, 0), std::invalid_argument);
  // Steps longer than a radian of the mode, and longer than the lag.
  EXPECT_THROW(
    good.simulate(Response{1.0, 1.0}, std::nullopt, 1.0, 1.0e-3, 5),
    std::invalid_argument);
  EXPECT_THROW(
    good.simulate(Response{1.0, 1.0e-7}, std::nullopt, 1.0, 1.0e-6, 5),
    std::invalid_argument);
  EXPECT_THROW(
    good.simulate(Response{1.0, 1.0}, std::nullopt, nan_value, 1.0e-5, 5),
    std::invalid_argument);
  // The burning zone may not reach into the nozzle, although the acoustic
  // length does.
  const ConvergentNozzle<double> nozzle {contours[0].nozzle()};
  EXPECT_THROW(
    ModalStability<double>::longitudinal(1.0, 1200.0, 1.02, nozzle, 1),
    std::invalid_argument);
}

//------------------------------------------------------------------------------
// Absorbers
//------------------------------------------------------------------------------

constexpr AbsorberGas<double> absorber_gas {25.0, 900.0};

TEST(CombustionStabilityTests, ASlotIsALadderOfMassesAndSprings)
{
  // The gas in a slot cut into thin slices, each a spring between two half
  // masses, from the closed bottom up. The error falls with the square of the
  // thickness.
  const double depth {0.05};
  const double resistance {700.0};
  const QuarterWaveResonator<double> slot {
    1.0e-4, depth, absorber_gas, resistance};
  const double inertia {absorber_gas.density};
  const double stiffness {
    absorber_gas.density * absorber_gas.speed_of_sound *
      absorber_gas.speed_of_sound};
  const auto ladder = [&](const double omega, const int slices)
  {
    const double thickness {depth / slices};
    const Complex half_mass {i_unit * omega * inertia * thickness / 2.0};
    Complex admittance {0.0};
    for (int i {0}; i < slices; ++i)
    {
      const Complex below {i == 0 ? Complex{0.0} :
        1.0 / (1.0 / admittance + half_mass)};
      admittance = 1.0 /
        (1.0 / (below + i_unit * omega * thickness / stiffness) + half_mass);
    }
    return resistance + 1.0 / admittance;
  };
  for (const double relative : {0.3, 0.8, 1.0, 1.4, 2.6})
  {
    const double omega {relative * slot.angular_frequency()};
    const Complex limit {
      (4.0 * ladder(omega, 400) - ladder(omega, 200)) / 3.0};
    const double wave {absorber_gas.density * absorber_gas.speed_of_sound};
    EXPECT_NEAR(std::abs(slot.impedance(omega) - limit), 0.0, 1.0e-6 * wave)
      << relative;
  }
  EXPECT_NEAR(
    slot.impedance(slot.angular_frequency()).imag(), 0.0, 1.0e-10);
}

TEST(CombustionStabilityTests, ACavityIsATubeIntoAVolumeForLongWaves)
{
  // The exact impedance of a tube of length l that ends in a spring differs
  // from the lumped one by the square of the length over the wave.
  const double area {2.0e-5};
  const double volume {6.0e-6};
  const double wave {absorber_gas.density * absorber_gas.speed_of_sound};
  const auto difference = [&](const double length)
  {
    const HelmholtzResonator<double> cavity {
      area, length, volume, absorber_gas, 300.0};
    const double omega {3000.0};
    const double k {omega / absorber_gas.speed_of_sound};
    const Complex spring {wave * area / (i_unit * k * volume)};
    const Complex tube {wave *
      (spring + i_unit * wave * std::tan(k * length)) /
      (wave + i_unit * spring * std::tan(k * length))};
    // The gas in the tube is itself a spring, area times length more volume.
    const Complex larger {wave * area / (i_unit * k *
      (volume + area * length))};
    const Complex lumped {cavity.impedance(omega) - 300.0 - spring + larger};
    return std::abs(tube - lumped) / std::abs(tube);
  };
  EXPECT_LT(difference(0.01), 2.0e-3);
  EXPECT_NEAR(difference(0.01) / difference(0.005), 4.0, 0.3);
}

TEST(CombustionStabilityTests, AbsorbedPowerFallsToHalfOverTheBandwidth)
{
  // At a given pressure amplitude the power is Re(1/z). It has its maximum 1/r
  // at resonance and half of it at two frequencies, found here by bisection.
  const auto half_power_width = [](const auto& resonator)
  {
    const double center {resonator.angular_frequency()};
    const auto edge = [&](double inside, double outside)
    {
      for (int i {0}; i < 80; ++i)
      {
        const double middle {(inside + outside) / 2.0};
        const double share {resonator.resistance() *
          (1.0 / resonator.impedance(middle)).real()};
        (share > 0.5 ? inside : outside) = middle;
      }
      return inside;
    };
    EXPECT_RELATIVE(
      (1.0 / resonator.impedance(center)).real(),
      1.0 / resonator.resistance(),
      1.0e-12);
    return edge(center, 1.9 * center) - edge(center, 1.0e-3 * center);
  };
  for (const double resistance : {500.0, 5000.0, 30000.0})
  {
    const HelmholtzResonator<double> cavity {
      3.0e-5, 0.012, 5.0e-6, absorber_gas, resistance};
    const QuarterWaveResonator<double> slot {
      3.0e-5, 0.03, absorber_gas, resistance};
    if (cavity.bandwidth() < cavity.angular_frequency())
    {
      EXPECT_RELATIVE(half_power_width(cavity), cavity.bandwidth(), 1.0e-10);
    }
    EXPECT_RELATIVE(half_power_width(slot), slot.bandwidth(), 1.0e-10);
  }
}

TEST(CombustionStabilityTests, ASlotAndItsStandInAgreeNearResonance)
{
  const double omega {12000.0};
  const QuarterWaveResonator<double> slot {QuarterWaveResonator<double>::tuned(
    4.0e-5, omega, absorber_gas, 800.0)};
  const HelmholtzResonator<double> cavity {slot.equivalent_helmholtz()};
  const HelmholtzResonator<double> tuned {HelmholtzResonator<double>::tuned(
    4.0e-5, cavity.effective_length(), omega, absorber_gas, 800.0)};
  EXPECT_RELATIVE(slot.angular_frequency(), omega, 1.0e-14);
  EXPECT_RELATIVE(cavity.angular_frequency(), omega, 1.0e-14);
  EXPECT_RELATIVE(tuned.volume(), cavity.volume(), 1.0e-14);
  // Value and slope agree, so what is left is of second order.
  const auto difference = [&](const double detuning)
  {
    return std::abs(slot.impedance(omega * (1.0 + detuning)) -
      cavity.impedance(omega * (1.0 + detuning)));
  };
  EXPECT_NEAR(difference(2.0e-3) / difference(1.0e-3), 4.0, 0.05);
}

TEST(CombustionStabilityTests, TheResistanceTakesTheWorkOfTheJet)
{
  // Over a period a loss K rho |u| u / 2 takes as much from the oscillation as
  // the resistance does.
  const double loss {1.7};
  const double density {25.0};
  const double amplitude {40.0};
  const double work_of_jet {integral(
    [&](const double phase)
    {
      const double u {amplitude * std::sin(phase)};
      return loss * density * std::abs(u) * u * u / 2.0;
    },
    0.0, pi, 400) / pi};
  const double resistance {jet_resistance(loss, density, amplitude)};
  EXPECT_RELATIVE(
    resistance * amplitude * amplitude / 2.0, work_of_jet, 1.0e-9);
  // At resonance the pressure amplitude is resistance times velocity.
  EXPECT_RELATIVE(
    resonant_jet_resistance(loss, density, resistance * amplitude),
    resistance,
    1.0e-14);
  EXPECT_EQ(jet_resistance(loss, density, 0.0), 0.0);
  // One hole alone carries 0.85 diameters along; holes that cover half the
  // wall 0.85 (1 - 0.7 / sqrt 2).
  EXPECT_RELATIVE(
    effective_opening_length(0.004, 0.01, 0.0), 0.0125, 1.0e-14);
  EXPECT_RELATIVE(
    effective_opening_length(0.004, 0.01, 0.5),
    0.004 + 0.0085 * (1.0 - 0.7 * std::sqrt(0.5)),
    1.0e-14);
}

TEST(CombustionStabilityTests, ADuctThatEndsInResonatorsHasTheModalRoots)
{
  // A closed duct whose one end holds the openings:
  // tanh(s L / a) = -(N A / S) rho a / z(s), solved as it stands. The modal
  // equation is the limit of small openings.
  const double radius {0.15};
  const double length {0.6};
  const double speed {1200.0};
  const double density {16.0};
  const CavityMode<double> mode {
    CylindricalCavity<double>{radius, length, speed}.mode(
      AcousticMode::FIRST_LONGITUDINAL)};
  const double omega {mode.angular_frequency()};
  const auto errors = [&](const double opening_share, const double detuning)
  {
    const std::size_t count {24};
    const double area {opening_share * pi * radius * radius / count};
    const HelmholtzResonator<double> resonator {
      HelmholtzResonator<double>::tuned(
        area, 0.02, detuning * omega, absorber_gas, 900.0)};
    const ModalAbsorber<double> absorber {
      ModalAbsorber<double>::around_the_face(resonator, count, mode, density)};
    const auto cavity = [&](const Complex s)
    {
      return s * s + absorber.bandwidth() * s +
        std::pow(detuning * omega, 2.0);
    };
    const auto duct = [&](const Complex s)
    {
      return std::tanh(s * length / speed) + opening_share * density * speed *
        s / (absorber_gas.density * 0.02 * cavity(s));
    };
    const auto modal = [&](const Complex s)
    {
      return (s * s + omega * omega) * cavity(s) +
        std::pow(absorber.coupling(), 2.0) * s * s;
    };
    const Complex first {
      i_unit * omega + absorber.first_order_change(omega)};
    const Complex exact {secant_root(duct, first)};
    const Complex by_modes {secant_root(modal, exact)};
    const double shift {std::abs(exact - i_unit * omega)};
    return std::pair{
      std::abs(first - exact) / shift, std::abs(by_modes - exact) / shift};
  };
  for (const double detuning : {0.7, 1.0, 1.25})
  {
    const auto [first, modal] = errors(1.0e-4, detuning);
    const auto [first_half, modal_half] = errors(5.0e-5, detuning);
    EXPECT_LT(modal_half, 1.0e-3) << detuning;
    EXPECT_NEAR(modal / modal_half, 2.0, 0.1) << detuning;
    EXPECT_LT(first_half, 0.12) << detuning;
    EXPECT_NEAR(first / first_half, 2.0, 0.3) << detuning;
  }
}

TEST(CombustionStabilityTests, TheCouplingIsTheWorkOnTheWallOverTheEnergy)
{
  // kappa^2 = N A <P^2 at the openings> rho a^2 / (rho_a l_e integral of P^2),
  // with the shape from the library and the integrals from quadrature.
  const double radius {0.18};
  const double length {0.3};
  const double speed {1250.0};
  const HelmholtzResonator<double> resonator {
    4.0e-5, 0.015, 1.4e-5, absorber_gas, 4000.0};
  for (const AcousticMode numbers : {
    AcousticMode{0, 1, 0}, AcousticMode{0, 0, 1}, AcousticMode{1, 2, 0},
    AcousticMode{2, 0, 0}, AcousticMode{0, 3, 1}})
  {
    const CavityMode<double> mode {
      CylindricalCavity<double>{radius, length, speed}.mode(numbers)};
    const std::size_t count {31};
    const ModalAbsorber<double> absorber {
      ModalAbsorber<double>::around_the_face(resonator, count, mode, 13.0)};
    const auto square = [&](const double r, const double azimuth,
      const double x)
    {
      return std::pow(mode.pressure_shape(r, azimuth, x), 2.0);
    };
    double at_openings {0.0};
    for (std::size_t j {0}; j < count; ++j)
    {
      at_openings += square(radius, 0.4 + 2.0 * pi * static_cast<double>(j) /
        static_cast<double>(count), 0.0);
    }
    const double reference {std::pow(
      bessel_j(numbers.tangential, mode.transverse_root()), 2.0)};
    const double energy {
      integral([&](const double r) { return square(r, 0.0, 0.0) * r; },
        0.0, radius, 200) *
      integral([&](const double t) { return square(radius, t, 0.0); },
        0.0, 2.0 * pi, 200) *
      integral([&](const double x) { return square(radius, 0.0, x); },
        0.0, length, 200) / (reference * reference)};
    EXPECT_RELATIVE(
      std::pow(absorber.coupling(), 2.0),
      resonator.opening_area() * at_openings * 13.0 * speed * speed /
        (absorber_gas.density * 0.015 * energy),
      1.0e-8) << numbers.tangential;
    EXPECT_EQ(absorber.angular_frequency(), resonator.angular_frequency());
    EXPECT_EQ(absorber.bandwidth(), resonator.bandwidth());
  }
}

TEST(CombustionStabilityTests, TooFewResonatorsLeaveAModeToTurnAway)
{
  // The work of the openings on cos m(phi - psi) must not depend on psi. Where
  // it does, some orientation is damped less than the ring promises, and that
  // is where the library refuses.
  const HelmholtzResonator<double> resonator {
    1.0e-5, 0.015, 3.0e-6, absorber_gas, 4000.0};
  const CylindricalCavity<double> cavity {0.18, 0.3, 1250.0};
  for (std::size_t m {0}; m <= 4; ++m)
  {
    const CavityMode<double> mode {
      cavity.mode(AcousticMode{0, m, m == 0 ? 1u : 0u})};
    for (std::size_t count {1}; count <= 12; ++count)
    {
      double least {infinity};
      double most {0.0};
      for (int orientation {0}; orientation < 60; ++orientation)
      {
        double work {0.0};
        for (std::size_t j {0}; j < count; ++j)
        {
          const double azimuth {2.0 * pi * static_cast<double>(j) /
            static_cast<double>(count) - orientation * pi / 60.0};
          work += std::pow(
            std::cos(static_cast<double>(m) * azimuth), 2.0);
        }
        least = std::min(least, work);
        most = std::max(most, work);
      }
      const auto attach = [&]()
      {
        return ModalAbsorber<double>::around_the_face(
          resonator, count, mode, 13.0);
      };
      if (most - least < 1.0e-9)
      {
        EXPECT_NO_THROW(attach()) << m << " " << count;
      }
      else
      {
        EXPECT_THROW(attach(), std::invalid_argument) << m << " " << count;
      }
    }
  }
}

TEST(CombustionStabilityTests, NoOtherBandwidthDampsAModeFaster)
{
  // At equal frequencies the product (s^2 + 2 D s + w^2)(s^2 + d s + w^2) +
  // k^2 s^2 is s^2 [(y + 2 D)(y + d) + k^2] with y = s + w^2 / s: two quadratic
  // equations, one after the other. A scan over d finds the best one without
  // the comparison of coefficients in the note.
  const HelmholtzResonator<double> resonator {
    4.0e-5, 0.015, 1.4e-5, absorber_gas, 4000.0};
  const CavityMode<double> mode {CylindricalCavity<double>{
    0.18, 0.3, 1250.0}.mode(AcousticMode::FIRST_TANGENTIAL)};
  const ModalAbsorber<double> absorber {
    ModalAbsorber<double>::around_the_face(resonator, 30, mode, 13.0)};
  const double k {absorber.coupling()};
  const double w {mode.angular_frequency()};
  for (const double relative_decay : {-0.4, 0.0, 0.3})
  {
    const double decay {relative_decay * k};
    const auto slowest = [&](const double bandwidth)
    {
      const Complex apart {std::sqrt(Complex{
        std::pow(decay - bandwidth / 2.0, 2.0) - k * k})};
      double fastest_growth {-infinity};
      for (const double sign : {-1.0, 1.0})
      {
        const Complex y {-decay - bandwidth / 2.0 + sign * apart};
        const Complex root {std::sqrt(y * y / 4.0 - w * w)};
        fastest_growth = std::max({fastest_growth,
          (y / 2.0 + root).real(), (y / 2.0 - root).real()});
      }
      return -fastest_growth;
    };
    const double best {absorber.best_bandwidth(decay).value()};
    EXPECT_RELATIVE(
      slowest(best), decay + absorber.greatest_added_damping(), 1.0e-6);
    for (int i {1}; i < 400; ++i)
    {
      EXPECT_LE(slowest(0.01 * i * k), slowest(best) + 1.0e-9 * k);
    }
    // The same rate from the quasi-polynomial, off the double root.
    for (const double bandwidth : {0.8 * best, 1.2 * best})
    {
      const DelayCharacteristic<double> product {
        {w * w * w * w, (2.0 * decay + bandwidth) * w * w,
          2.0 * w * w + 2.0 * decay * bandwidth + k * k,
          2.0 * decay + bandwidth, 1.0},
        {}};
      EXPECT_NEAR(
        product.dominant_root().real(), -slowest(bandwidth), 1.0e-9 * w);
    }
  }
  EXPECT_FALSE(absorber.best_bandwidth(-0.51 * k).has_value());
  EXPECT_FALSE(absorber.best_bandwidth(-0.5 * k).has_value());
  EXPECT_TRUE(absorber.best_bandwidth(-0.49 * k).has_value());
}

TEST(CombustionStabilityTests, TheModalEquationWithAnAbsorberIsItsParts)
{
  // F(s) from the balance of mode, combustion and cavity, before it is
  // multiplied out.
  const ModalStability<double> mode {tangential_mode()};
  const HelmholtzResonator<double> resonator {
    4.0e-5, 0.015, 1.1e-5, absorber_gas, 3000.0};
  const ModalAbsorber<double> absorber {ModalAbsorber<double>::around_the_face(
    resonator, 30, mode.mode(), 13.0)};
  const CombustionResponse<double> response {1.4, 2.2e-4};
  const DelayCharacteristic<double> function {
    mode.characteristic(response, absorber)};
  const double omega {mode.angular_frequency()};
  for (const Complex s : {
    Complex{300.0, 9000.0}, Complex{-2000.0, 14000.0}, Complex{500.0, 0.0}})
  {
    const Complex cavity {s * s + absorber.bandwidth() * s +
      std::pow(absorber.angular_frequency(), 2.0)};
    const Complex balance {s * s + 2.0 * mode.damping_rate() * s +
      omega * omega + std::pow(absorber.coupling(), 2.0) * s * s / cavity -
      2.0 * mode.driving_rate() * response.interaction_index * s *
        (1.0 - std::exp(-s * response.sensitive_lag))};
    EXPECT_NEAR(
      std::abs(function.value(s) / (balance * cavity) - 1.0), 0.0, 1.0e-12);
  }
  // The record of the coupled equations grows at the rate of the root. The
  // resistance is far from the best, so that one root dominates.
  const Complex root {mode.dominant_root(response, absorber)};
  const double step {0.02 / omega};
  const DelayTrajectory<double, 4> trajectory {
    mode.simulate(response, absorber, 1.0e-3, step, 60000)};
  std::vector<double> late {};
  for (std::size_t i {30000}; i < trajectory.states.size(); i += 20)
  {
    late.push_back(trajectory.states[i][0]);
  }
  const Complex found {fit_oscillation(late, 20.0 * step)};
  EXPECT_NEAR(std::abs(found - root) / omega, 0.0, 1.0e-6);
  // The third state is the solution of w'' + d w' + w_r^2 w = P.
  const auto& states {trajectory.states};
  for (const std::size_t i : {500u, 4000u, 20000u})
  {
    const double second {(states[i + 1][2] - 2.0 * states[i][2] +
      states[i - 1][2]) / (step * step)};
    const double first {
      (states[i + 1][2] - states[i - 1][2]) / (2.0 * step)};
    EXPECT_NEAR(
      second + absorber.bandwidth() * first +
        std::pow(absorber.angular_frequency(), 2.0) * states[i][2],
      states[i][0],
      1.0e-3 * std::abs(second) + 1.0e-7);
  }
}

TEST(CombustionStabilityTests, ImpossibleAbsorbersAreRefused)
{
  using Cavity = HelmholtzResonator<double>;
  using Slot = QuarterWaveResonator<double>;
  const AbsorberGas<double> gas {absorber_gas};
  EXPECT_NO_THROW(Cavity(1.0e-5, 0.01, 1.0e-6, gas, 0.0));
  for (const double bad : {0.0, -1.0, nan_value})
  {
    EXPECT_THROW(Cavity(bad, 0.01, 1e-6, gas, 1.0), std::invalid_argument);
    EXPECT_THROW(Cavity(1e-5, bad, 1e-6, gas, 1.0), std::invalid_argument);
    EXPECT_THROW(Cavity(1e-5, 0.01, bad, gas, 1.0), std::invalid_argument);
    EXPECT_THROW(
      Cavity(1e-5, 0.01, 1e-6, {bad, 900.0}, 1.0), std::invalid_argument);
    EXPECT_THROW(
      Cavity(1e-5, 0.01, 1e-6, {25.0, bad}, 1.0), std::invalid_argument);
    EXPECT_THROW(
      Cavity::tuned(1e-5, 0.01, bad, gas, 1.0), std::invalid_argument);
    EXPECT_THROW(Slot(bad, 0.01, gas, 1.0), std::invalid_argument);
    EXPECT_THROW(Slot(1e-5, bad, gas, 1.0), std::invalid_argument);
    EXPECT_THROW(Slot(1e-5, 0.01, {bad, 900.0}, 1.0), std::invalid_argument);
    EXPECT_THROW(Slot::tuned(1e-5, bad, gas, 1.0), std::invalid_argument);
    EXPECT_THROW(jet_resistance(bad, 25.0, 1.0), std::invalid_argument);
    EXPECT_THROW(jet_resistance(1.0, bad, 1.0), std::invalid_argument);
    EXPECT_THROW(
      resonant_jet_resistance(bad, 25.0, 1.0), std::invalid_argument);
    EXPECT_THROW(effective_opening_length(0.01, bad, 0.1),
      std::invalid_argument);
  }
  for (const double bad : {-1.0, nan_value, infinity})
  {
    EXPECT_THROW(Cavity(1e-5, 0.01, 1e-6, gas, bad), std::invalid_argument);
    EXPECT_THROW(Slot(1e-5, 0.01, gas, bad), std::invalid_argument);
    EXPECT_THROW(jet_resistance(1.0, 25.0, bad), std::invalid_argument);
    EXPECT_THROW(
      resonant_jet_resistance(1.0, 25.0, bad), std::invalid_argument);
    EXPECT_THROW(effective_opening_length(bad, 0.01, 0.1),
      std::invalid_argument);
    EXPECT_THROW(effective_opening_length(0.01, 0.01, bad),
      std::invalid_argument);
  }
  EXPECT_THROW(effective_opening_length(0.01, 0.01, 1.0),
    std::invalid_argument);
  const CylindricalCavity<double> chamber {0.18, 0.3, 1250.0};
  const Cavity cavity {1.0e-3, 0.01, 1.0e-6, gas, 1.0};
  const auto attach = [&](const std::size_t count, const AcousticMode mode,
    const double density)
  {
    return ModalAbsorber<double>::around_the_face(
      cavity, count, chamber.mode(mode), density);
  };
  EXPECT_NO_THROW(attach(101, AcousticMode::FIRST_TANGENTIAL, 13.0));
  // The face has 0.1018 m^2.
  EXPECT_THROW(attach(102, AcousticMode::FIRST_TANGENTIAL, 13.0),
    std::invalid_argument);
  EXPECT_THROW(attach(0, AcousticMode::FIRST_RADIAL, 13.0),
    std::invalid_argument);
  EXPECT_THROW(attach(9, AcousticMode{0, 0, 0}, 13.0), std::invalid_argument);
  EXPECT_THROW(attach(9, AcousticMode::FIRST_RADIAL, 0.0),
    std::invalid_argument);
}

//------------------------------------------------------------------------------
// Quasi-polynomials
//------------------------------------------------------------------------------

/// The roots with a real part above `left`, with an imaginary part from zero to
/// the radius that holds them, from Newton's method on a grid, each once.
std::vector<Complex> roots_from_a_grid(
  const DelayCharacteristic<double>& function,
  const double left,
  const double radius)
{
  const int points {60};
  std::vector<Complex> roots {};
  for (int i {0}; i <= points; ++i)
  {
    for (int j {0}; j <= points; ++j)
    {
      Complex s {
        left + (radius - left) * i / points, radius * j / points};
      Complex step {1.0};
      for (int k {0}; k < 80 && std::abs(step) > 1.0e-14 * radius; ++k)
      {
        step = function.value(s) / function.derivative(s);
        s -= step;
      }
      s = Complex{s.real(), std::abs(s.imag())};
      if (!(std::abs(step) <= 1.0e-12 * radius) || s.real() <= left)
      {
        continue;
      }
      if (s.imag() < 1.0e-9 * radius)
      {
        s = s.real();
      }
      if (std::none_of(roots.begin(), roots.end(), [&](const Complex root)
        { return std::abs(root - s) < 1.0e-7 * radius; }))
      {
        roots.push_back(s);
      }
    }
  }
  return roots;
}

TEST(CombustionStabilityTests, TheCountMeetsEveryRootThatNewtonFinds)
{
  Draw draw {2026};
  int growing {0};
  for (int trial {0}; trial < 40; ++trial)
  {
    const std::size_t degree {1 + static_cast<std::size_t>(trial % 4)};
    std::vector<double> undelayed {};
    for (std::size_t k {0}; k < degree; ++k)
    {
      undelayed.push_back(draw.between(-4.0, 6.0));
    }
    undelayed.push_back(draw.between(0.5, 2.0));
    std::vector<DelayTerm<double>> delayed {};
    for (int j {0}; j < 2; ++j)
    {
      DelayTerm<double> term {draw.between(0.0, 1.5), {}};
      for (std::size_t k {0}; k < degree; ++k)
      {
        term.coefficients.push_back(draw.between(-2.0, 2.0));
      }
      delayed.push_back(term);
    }
    const DelayCharacteristic<double> function {undelayed, delayed};
    const double left {-0.6};
    const std::vector<Complex> roots {
      roots_from_a_grid(function, left, function.root_radius() + 1.0)};
    for (const double line : {-0.4, 0.0, 0.7})
    {
      std::size_t expected {0};
      for (const Complex root : roots)
      {
        if (root.real() > line)
        {
          expected += root.imag() > 0.0 ? 2 : 1;
        }
      }
      EXPECT_EQ(function.roots_right_of(line), expected)
        << trial << " " << line;
      growing += line == 0.0 && expected > 0;
    }
    for (const Complex root : roots)
    {
      EXPECT_TRUE(root.real() <= 0.0 ||
        std::abs(root) < function.root_radius());
    }
    if (!roots.empty())
    {
      const Complex rightmost {*std::max_element(
        roots.begin(), roots.end(), [](const Complex a, const Complex b)
        { return a.real() < b.real(); })};
      EXPECT_NEAR(
        std::abs(function.dominant_root() - rightmost), 0.0, 1.0e-10)
        << trial;
    }
  }
  EXPECT_GT(growing, 10);
}

TEST(CombustionStabilityTests, AFactorAddsItsRootAndNothingElse)
{
  // (1 + s + 3 e^(-s)) (s - c): the roots of the first factor, and c.
  const DelayCharacteristic<double> plain {{1.0, 1.0}, {{1.0, {3.0}}}};
  const Complex root {plain.dominant_root()};
  for (const double c : {-2.0, 0.2, 5.0})
  {
    const DelayCharacteristic<double> product {
      {-c, 1.0 - c, 1.0}, {{1.0, {-3.0 * c, 3.0}}}};
    const Complex expected {c > root.real() ? Complex{c} : root};
    EXPECT_NEAR(std::abs(product.dominant_root() - expected), 0.0, 1.0e-13);
    for (const double line : {-1.0, 0.0, 2.0})
    {
      EXPECT_EQ(
        product.roots_right_of(line),
        plain.roots_right_of(line) + (c > line ? 1u : 0u));
    }
  }
}

TEST(CombustionStabilityTests, AWeakDelayedLoopBesideAStiffOneIsNoTrap)
{
  // a + theta s + K e^(-s tau) with a tau / theta = 9500: the polynomial has its
  // root near -8e5, the delay makes roots near -470. Steps to the left that
  // follow the first alone meet e^19 times as many roots. The equation
  // s = [ln(K / (a + theta s)) + i pi] / tau contracts.
  const double a {200.0};
  const double theta {2.4e-4};
  const double k {1.0};
  const double tau {1.14e-2};
  Complex s {0.0};
  for (int i {0}; i < 30; ++i)
  {
    s = (std::log(k / (a + theta * s)) + i_unit * pi) / tau;
  }
  const DelayCharacteristic<double> function {{a, theta}, {{tau, {k}}}};
  // The next pair is 4e-5 further to the left, within the margin of 1e-9 of the
  // radius, so either is an answer.
  const Complex root {function.dominant_root()};
  EXPECT_NEAR(std::abs(function.value(root)), 0.0, 1.0e-9);
  EXPECT_NEAR(root.real(), s.real(), 1.0e-9 * function.root_radius());
}

TEST(CombustionStabilityTests, MultipleRootsAreCountedAndFound)
{
  // (s + 1)^2 (s + 4), and s^2 + 1 on the axis itself.
  const DelayCharacteristic<double> twice {{4.0, 9.0, 6.0, 1.0}, {}};
  EXPECT_EQ(twice.roots_right_of(-1.1), 2u);
  EXPECT_EQ(twice.roots_right_of(-0.9), 0u);
  EXPECT_NEAR(std::abs(twice.dominant_root() + 1.0), 0.0, 1.0e-6);
  const DelayCharacteristic<double> neutral {{1.0, 0.0, 1.0}, {}};
  EXPECT_THROW(neutral.roots_right_of(0.0), std::invalid_argument);
  EXPECT_EQ(neutral.roots_right_of(-1.0e-6), 2u);
  EXPECT_NEAR(std::abs(neutral.dominant_root() - i_unit), 0.0, 1.0e-14);
  // A root on the axis does not hide one to the right of it.
  const DelayCharacteristic<double> hidden {{-2.0, 1.0, -2.0, 1.0}, {}};
  EXPECT_NEAR(std::abs(hidden.dominant_root() - 2.0), 0.0, 1.0e-13);
  const DelayCharacteristic<double> resting {{0.0, 0.0, 3.0}, {}};
  EXPECT_EQ(resting.dominant_root(), Complex{0.0});
  EXPECT_EQ(resting.root_radius(), 0.0);
}

TEST(CombustionStabilityTests, FunctionsOfTheWrongKindAreRefused)
{
  using Function = DelayCharacteristic<double>;
  using Coefficients = std::vector<double>;
  EXPECT_THROW(Function({}, {}), std::invalid_argument);
  EXPECT_THROW(Function({1.0, 0.0}, {}), std::invalid_argument);
  EXPECT_THROW(Function({1.0, nan_value}, {}), std::invalid_argument);
  EXPECT_THROW(
    Function({1.0, 1.0}, {{1.0, Coefficients{0.0, 1.0}}}),
    std::invalid_argument);
  EXPECT_THROW(
    Function({1.0, 1.0}, {{-1.0, Coefficients{1.0}}}), std::invalid_argument);
  EXPECT_THROW(
    Function({1.0, 1.0}, {{infinity, Coefficients{1.0}}}),
    std::invalid_argument);
  EXPECT_THROW(
    Function({1.0, 1.0}, {{1.0, Coefficients{nan_value}}}),
    std::invalid_argument);
  // Zeros of the highest powers do not count.
  EXPECT_NO_THROW(
    Function({1.0, 1.0, 0.0}, {{1.0, Coefficients{2.0, 0.0}}}));
  EXPECT_THROW(
    Function({1.0, 1.0}, {}).roots_right_of(nan_value), std::invalid_argument);
  // Some hundred thousand growing roots are too many to count.
  EXPECT_THROW(
    Function({1.0, 1.0}, {{1.0, Coefficients{1.0e6}}}).roots_right_of(0.0),
    std::invalid_argument);
}

//------------------------------------------------------------------------------
// Delay equations in time
//------------------------------------------------------------------------------

TEST(CombustionStabilityTests, ASmoothSolutionIsFollowedToFourthOrder)
{
  // x' = cos t + x(t - 0.7) - sin(t - 0.7) - 2 [x(t - 1.9) - sin(t - 1.9)] has
  // the solution sin t if it starts on it.
  const auto error = [](const int steps)
  {
    const double end {8.0};
    const DelayTrajectory<double, 1> trajectory {integrate_delay_equation<1>(
      [](const double t) { return std::array<double, 1>{std::sin(t)}; },
      [](const double t, const std::array<double, 1>&, const auto& earlier)
      {
        return std::array<double, 1> {std::cos(t) +
          earlier(0.7)[0] - std::sin(t - 0.7) -
          2.0 * (earlier(1.9)[0] - std::sin(t - 1.9))};
      },
      std::vector<double>{0.7, 1.9},
      end / steps,
      static_cast<std::size_t>(steps))};
    EXPECT_EQ(trajectory.states.size(), static_cast<std::size_t>(steps) + 1);
    return std::abs(trajectory.states.back()[0] - std::sin(end));
  };
  const double order {std::log2(error(160) / error(640)) / 2.0};
  EXPECT_GT(order, 3.7);
  EXPECT_LT(order, 4.6);
  EXPECT_LT(error(640), 2.0e-10);
}

TEST(CombustionStabilityTests, RecordsGiveBackTheirGrowth)
{
  Draw draw {7};
  for (int trial {0}; trial < 30; ++trial)
  {
    const double omega {draw.between(10.0, 5000.0)};
    const double growth {draw.between(-0.05, 0.05) * omega};
    const double interval {draw.between(0.05, 2.9) / omega};
    std::vector<double> samples {};
    for (int k {0}; k < 120; ++k)
    {
      const double t {k * interval};
      samples.push_back(
        3.0e6 * std::exp(growth * t) * std::cos(omega * t + 0.4));
    }
    const Complex found {fit_oscillation(samples, interval)};
    EXPECT_NEAR(
      std::abs(found - Complex{growth, omega}) / omega, 0.0, 1.0e-10);
  }
  const auto fit = [](const std::function<double(double)>& f, const int count)
  {
    std::vector<double> samples {};
    for (int k {0}; k < count; ++k)
    {
      samples.push_back(f(k));
    }
    return fit_oscillation(samples, 1.0);
  };
  EXPECT_THROW(fit([](const double k) { return std::exp(-0.1 * k); }, 20),
    std::invalid_argument);
  EXPECT_THROW(fit([](const double k)
    { return std::pow(0.9, k) + std::pow(0.5, k); }, 20),
    std::invalid_argument);
  EXPECT_THROW(fit([](const double) { return 0.0; }, 20),
    std::invalid_argument);
  EXPECT_THROW(fit([](const double k) { return std::cos(k); }, 3),
    std::invalid_argument);
  EXPECT_THROW(fit([](const double) { return nan_value; }, 20),
    std::invalid_argument);
  EXPECT_THROW(
    fit_oscillation(std::vector<double>{1.0, 0.0, -1.0, 0.0}, 0.0),
    std::invalid_argument);
}

//------------------------------------------------------------------------------
// Chug
//------------------------------------------------------------------------------

ChugModel<double> common_model(const double stiffness, const double lag)
{
  const PropellantLoop<double> loop {1.0 / (2.0 * stiffness), 0.0, lag};
  return ChugModel<double> {1.0e-3, 3.0, 0.0, loop, loop};
}

TEST(CombustionStabilityTests, AChamberWithItsRealLawsGrowsAtThePredictedRate)
{
  // Gas law, orifice law, inertia of the lines, choked nozzle with a c* that
  // depends on the mixture that burns: nothing is linearized. A disturbance of
  // 1e-6 then grows or decays at the rate of the dominant root.
  struct Case
  {
    double oxidizer_lag;
    double fuel_lag;
    double oxidizer_inertance;
    double fuel_inertance;
    double oxidizer_drop;
  };
  const double pressure {8.0e6};
  const double oxidizer_flow {120.0};
  const double fuel_flow {40.0};
  const double slope {-0.12};
  const double residence_time {1.3e-3};
  const double fuel_drop {1.6e6};
  const double fuel_line_drop {0.3e6};
  for (const Case& c : {
    Case{1.1e-3, 0.4e-3, 0.0, 0.0, 1.1e6},
    Case{0.7e-3, 0.7e-3, 9.0, 30.0, 1.1e6},
    Case{2.6e-3, 0.9e-3, 20.0, 0.0, 0.8e6},
    Case{3.0e-3, 1.0e-3, 14.0, 25.0, 1.4e6}})
  {
    const ChugModel<double> model {
      residence_time,
      oxidizer_flow / fuel_flow,
      slope,
      PropellantLoop<double>::liquid(
        LiquidFeed<double>{oxidizer_flow, pressure, c.oxidizer_drop, 0.0,
          c.oxidizer_inertance},
        c.oxidizer_lag),
      PropellantLoop<double>::liquid(
        LiquidFeed<double>{fuel_flow, pressure, fuel_drop, fuel_line_drop,
          c.fuel_inertance},
        c.fuel_lag)};
    const Complex root {model.dominant_root()};

    // Pressure, oxidizer flow, fuel flow over their steady values.
    using State = std::array<double, 3>;
    const auto quasi_steady = [&](const double drop, const double p)
    {
      return std::sqrt((drop + pressure * (1.0 - p)) / drop);
    };
    const double oxidizer_drop {c.oxidizer_drop};
    const double whole_fuel_drop {fuel_drop + fuel_line_drop};
    const auto flows = [&](const State& state)
    {
      return std::pair{
        c.oxidizer_inertance > 0.0 ? state[1] :
          quasi_steady(oxidizer_drop, state[0]),
        c.fuel_inertance > 0.0 ? state[2] :
          quasi_steady(whole_fuel_drop, state[0])};
    };
    const double step {1.0e-5};
    const std::size_t steps {6000};
    const DelayTrajectory<double, 3> trajectory {integrate_delay_equation<3>(
      [](const double t)
      {
        return State{t < 0.0 ? 1.0 : 1.0 + 1.0e-6, 1.0, 1.0};
      },
      [&](const double, const State& state, const auto& earlier)
      {
        const double oxidizer {flows(earlier(c.oxidizer_lag)).first};
        const double fuel {flows(earlier(c.fuel_lag)).second};
        const double gas_velocity {std::pow(oxidizer / fuel, slope)};
        const auto acceleration = [&](const double inertance,
          const double flow, const double drop, const double relative)
        {
          return inertance == 0.0 ? 0.0 :
            (drop + pressure * (1.0 - state[0]) - drop * relative * relative) /
              (inertance * flow);
        };
        return State{
          ((oxidizer_flow * oxidizer + fuel_flow * fuel) /
            (oxidizer_flow + fuel_flow) - state[0] / gas_velocity) /
            residence_time,
          acceleration(
            c.oxidizer_inertance, oxidizer_flow, oxidizer_drop, state[1]),
          acceleration(
            c.fuel_inertance, fuel_flow, whole_fuel_drop, state[2])};
      },
      std::vector<double>{c.oxidizer_lag, c.fuel_lag},
      step,
      steps)};
    // Late enough for one root alone, early enough for a small disturbance and
    // for a record above the rounding of 1.
    std::vector<double> record {};
    const double range {root.real() > 0.0 ? 7.0 : -5.0};
    const std::size_t last {std::min(
      steps, static_cast<std::size_t>(range / root.real() / step))};
    for (std::size_t i {last / 2}; i <= last; i += 20)
    {
      record.push_back(trajectory.states[i][0] - 1.0);
    }
    const Complex found {fit_oscillation(record, 20.0 * step)};
    EXPECT_NEAR(std::abs(found - root) / std::abs(root), 0.0, 2.0e-3)
      << root << " " << found;
  }
}

TEST(CombustionStabilityTests, WithoutALagTheChamberIsACubicWithStableRoots)
{
  // Without a delay F is a polynomial; Routh's criterion a_1 a_2 > a_0 a_3
  // decides, and the smallest decay is that of the slowest of three roots.
  Draw draw {99};
  for (int trial {0}; trial < 40; ++trial)
  {
    const double theta {draw.between(0.5, 5.0)};
    const double first {draw.between(0.05, 8.0)};
    const double second {draw.between(0.05, 8.0)};
    const double oxidizer {draw.between(0.0, 30.0)};
    const double fuel {draw.between(0.0, 30.0)};
    const ChugModel<double> model {
      theta, 1.0, 0.0,
      PropellantLoop<double>{2.0 * oxidizer, first, 0.0},
      PropellantLoop<double>{2.0 * fuel, second, 0.0}};
    EXPECT_RELATIVE(model.oxidizer_gain(), oxidizer, 1.0e-14);
    EXPECT_RELATIVE(model.fuel_gain(), fuel, 1.0e-14);
    const std::array<double, 4> a {
      1.0 + oxidizer + fuel,
      theta + first + second + oxidizer * second + fuel * first,
      theta * (first + second) + first * second,
      theta * first * second};
    EXPECT_GT(a[1] * a[2], a[0] * a[3]);
    EXPECT_EQ(model.unstable_root_count(), 0u);
    // All three roots at once, by the iteration of Weierstrass.
    std::array<Complex, 3> roots {
      Complex{0.4, 0.9}, Complex{-0.65, 0.72}, Complex{-0.908, -0.297}};
    for (int i {0}; i < 300; ++i)
    {
      for (std::size_t j {0}; j < 3; ++j)
      {
        const Complex s {roots[j]};
        const Complex value {
          ((s + a[2] / a[3]) * s + a[1] / a[3]) * s + a[0] / a[3]};
        roots[j] -= value / ((s - roots[(j + 1) % 3]) *
          (s - roots[(j + 2) % 3]));
      }
    }
    const double slowest {std::max({
      roots[0].real(), roots[1].real(), roots[2].real()})};
    EXPECT_LT(slowest, 0.0);
    EXPECT_NEAR(model.dominant_root().real() / slowest, 1.0, 1.0e-6);
  }
}

TEST(CombustionStabilityTests, TheChamberRingsOnItsNeutralCurve)
{
  // At the neutral lag the dominant root is purely imaginary, with the
  // frequency that belongs to it, also with inertia in both lines.
  const auto model = [](const double lag)
  {
    return ChugModel<double> {
      1.4e-3, 2.6, -0.08,
      PropellantLoop<double>{3.4, 0.9e-3, lag},
      PropellantLoop<double>{2.1, 0.4e-3, lag}};
  };
  const NeutralLag<double> neutral {model(0.0).neutral_common_lag().value()};
  const Complex root {model(neutral.combustion_lag).dominant_root()};
  EXPECT_NEAR(
    std::abs(root / neutral.angular_frequency - i_unit), 0.0, 1.0e-12);
  for (int i {1}; i < 20; ++i)
  {
    EXPECT_EQ(
      model(neutral.combustion_lag * 0.0499 * i).unstable_root_count(), 0u);
    EXPECT_GE(
      model(neutral.combustion_lag * (1.0 + 0.3 * i)).unstable_root_count(),
      2u);
  }

  // Two lags, the fuel burning at once: |1 + K_f + i omega theta| = K_o gives
  // the frequency, and the chamber is stable at every lag if K_o < 1 + K_f.
  const double k_o {2.4};
  const double k_f {0.9};
  const auto split = [&](const double lag)
  {
    return ChugModel<double> {
      1.0, 1.0, 0.0,
      PropellantLoop<double>{2.0 * k_o, 0.0, lag},
      PropellantLoop<double>{2.0 * k_f, 0.0, 0.0}};
  };
  const double omega {std::sqrt(k_o * k_o - (1.0 + k_f) * (1.0 + k_f))};
  const double lag {(pi - std::atan2(omega, 1.0 + k_f)) / omega};
  EXPECT_NEAR(
    std::abs(split(lag).dominant_root() - i_unit * omega), 0.0, 1.0e-12);
}

TEST(CombustionStabilityTests, EqualLineInertiasLeaveASlowMotionOfTheFlows)
{
  // With one inertia time T for both lines the flows can be disturbed so that
  // what burns stays the same. They return like e^(-t/T) and the pressure does
  // not move, whatever the gains and the lags are.
  const double inertia_time {8.0e-3};
  const ChugModel<double> model {
    1.0e-3, 2.5, 0.05,
    PropellantLoop<double>{0.9, inertia_time, 0.4e-3},
    PropellantLoop<double>{1.4, inertia_time, 0.9e-3}};
  const DelayCharacteristic<double> function {model.characteristic()};
  EXPECT_NEAR(
    std::abs(function.value(-1.0 / inertia_time)), 0.0, 1.0e-14);
  EXPECT_NEAR(
    std::abs(model.dominant_root() * inertia_time + 1.0), 0.0, 1.0e-10);
}

TEST(CombustionStabilityTests, TheRuleOfThumbIsAStatementAboutTime)
{
  // From the condition |1 + i W| = K and its angle, solved here by a scan of
  // Nyquist's curve for the largest lag at which it does not enclose zero.
  for (const double stiffness : {0.06, 0.1, 0.15, 0.2, 0.3, 0.45})
  {
    const double ratio {neutral_lag_ratio(stiffness).value()};
    EXPECT_EQ(
      common_model(stiffness, 0.999 * ratio * 1.0e-3).unstable_root_count(),
      0u);
    EXPECT_EQ(
      common_model(stiffness, 1.001 * ratio * 1.0e-3).unstable_root_count(),
      2u);
    EXPECT_RELATIVE(neutral_stiffness_ratio(ratio), stiffness, 1.0e-13);
  }
  // 15 percent of drop hold for 0.59 residence times, 20 percent for 0.87.
  EXPECT_NEAR(neutral_lag_ratio(0.15).value(), 0.590, 5.0e-4);
  EXPECT_NEAR(neutral_lag_ratio(0.20).value(), 0.865, 5.0e-4);
  EXPECT_FALSE(neutral_lag_ratio(0.5).has_value());
  // s = lag / (pi theta) for short lags, one half for long ones.
  EXPECT_NEAR(neutral_stiffness_ratio(1.0e-4) * pi / 1.0e-4, 1.0, 1.0e-4);
  EXPECT_NEAR(neutral_stiffness_ratio(1.0e4), 0.5, 1.0e-6);
}

TEST(CombustionStabilityTests, TheSimulatedChamberHasItsPiecewiseSolution)
{
  // Before the first lag the chamber only relaxes; in the second interval the
  // flow that was lost at the start is missing. The jump at t = 0 costs a first
  // order error, once; growth rates are read from later and do not feel it.
  const double lag {0.8e-3};
  const double theta {1.0e-3};
  const double gain {2.5};
  const ChugModel<double> model {common_model(0.2, lag)};
  const auto exact = [&](const double t)
  {
    const double later {std::max(t - lag, 0.0)};
    return std::exp(-t / theta) -
      gain * later / theta * std::exp(-later / theta);
  };
  const auto error = [&](const std::size_t steps_per_lag)
  {
    const double step {lag / static_cast<double>(steps_per_lag)};
    const DelayTrajectory<double, 3> trajectory {
      model.simulate(1.0, step, 2 * steps_per_lag)};
    EXPECT_EQ(trajectory.states[0][1], -gain);
    EXPECT_NEAR(trajectory.states[steps_per_lag / 2][0], exact(lag / 2.0),
      1.0e-9);
    for (const std::array<double, 3>& state : trajectory.states)
    {
      EXPECT_NEAR(state[1], -gain * state[0], 1.0e-15);
      EXPECT_EQ(state[1], state[2]);
    }
    return std::abs(trajectory.states.back()[0] - exact(2.0 * lag));
  };
  EXPECT_LT(error(400), 2.0e-3);
  EXPECT_NEAR(error(100) / error(400), 4.0, 0.5);
}

TEST(CombustionStabilityTests, TheRecordOfAChamberWithLongLinesBalances)
{
  // The three balances integrated over time from the start of the record, by
  // Simpson's rule on its own samples. Two lines, two lags, all different:
  //   T_i mu_i(t) = -integral of (g_i pi + mu_i),
  //   theta (pi(t) - pi(0)) = integral of what burns less what leaves.
  const double theta {1.0e-3};
  const double ratio {2.5};
  const double slope {0.05};
  const std::array<double, 2> gain {1.9, 1.4};
  const std::array<double, 2> inertia_time {0.7e-3, 1.6e-3};
  // The lags are whole pairs of steps, so that no kink lies inside a panel.
  const double step {5.0e-6};
  const std::array<std::size_t, 2> lag {80, 180};
  const std::array<double, 2> weight {
    ratio / (1.0 + ratio) + slope, 1.0 / (1.0 + ratio) - slope};
  const ChugModel<double> model {
    theta, ratio, slope,
    PropellantLoop<double>{gain[0], inertia_time[0], 80 * step},
    PropellantLoop<double>{gain[1], inertia_time[1], 180 * step}};
  const double start {0.01};
  const std::vector<std::array<double, 3>> states {
    model.simulate(start, step, 2000).states};
  EXPECT_EQ(states[0][0], start);
  EXPECT_EQ(states[0][1], 0.0);
  EXPECT_EQ(states[0][2], 0.0);
  const auto earlier = [&](const std::size_t k, const std::size_t i)
  {
    return k < lag[i] ? 0.0 : states[k - lag[i]][i + 1];
  };
  const auto rates = [&](const std::size_t k)
  {
    return std::array<double, 3> {
      weight[0] * earlier(k, 0) + weight[1] * earlier(k, 1) - states[k][0],
      -gain[0] * states[k][0] - states[k][1],
      -gain[1] * states[k][0] - states[k][2]};
  };
  std::array<double, 3> gathered {};
  double largest_flow {0.0};
  for (std::size_t k {2}; k < states.size(); k += 2)
  {
    for (std::size_t i {0}; i < 3; ++i)
    {
      gathered[i] += step / 3.0 *
        (rates(k - 2)[i] + 4.0 * rates(k - 1)[i] + rates(k)[i]);
    }
    EXPECT_NEAR(theta * (states[k][0] - start), gathered[0], 1.0e-14);
    EXPECT_NEAR(inertia_time[0] * states[k][1], gathered[1], 1.0e-14);
    EXPECT_NEAR(inertia_time[1] * states[k][2], gathered[2], 1.0e-14);
    largest_flow = std::max(largest_flow, std::abs(states[k][1]));
  }
  EXPECT_GT(largest_flow, 0.1 * start);
}

TEST(CombustionStabilityTests, GainsComeFromTheOperatingPoint)
{
  // The steady flow of a liquid through line and injector from a tank, and its
  // relative slope against the pressure by a difference.
  const LiquidFeed<double> feed {100.0, 1.0e7, 1.5e6, 0.5e6, 400.0};
  const PropellantLoop<double> loop {
    PropellantLoop<double>::liquid(feed, 1.0e-3)};
  const auto flow = [](const double face_pressure)
  {
    return 100.0 * std::sqrt((1.2e7 - face_pressure) / 2.0e6);
  };
  EXPECT_RELATIVE(
    loop.flow_gain(),
    -(flow(1.0e7 + 10.0) - flow(1.0e7 - 10.0)) / 20.0 * 1.0e7 / 100.0,
    1.0e-7);
  // The line alone: I dm/dt = -(pressure lost at a flow 1 percent too high).
  EXPECT_RELATIVE(
    loop.inertia_time(),
    400.0 * 0.01 * 100.0 / (2.0e6 * (1.01 * 1.01 - 1.0)),
    6.0e-3);
  const InjectedFluid<double> liquid {IncompressibleLiquid<double>{1100.0}};
  EXPECT_RELATIVE(
    PropellantLoop<double>::from_manifold(liquid, 0.2, 0.0).flow_gain(),
    2.5,
    1.0e-14);
  // A gas: from its mass flux by a difference, and none once it is choked.
  const InjectedFluid<double> gas {
    CombustionProducts<double>{700.0, 0.02, 1.3}};
  const double flux_slope {(gas.mass_flux(1.0, 1.2e7, 1.0001e7) -
    gas.mass_flux(1.0, 1.2e7, 0.9999e7)) / 2.0e-4};
  EXPECT_RELATIVE(
    PropellantLoop<double>::from_manifold(gas, 0.2, 0.0).flow_gain(),
    -flux_slope / gas.mass_flux(1.0, 1.2e7, 1.0e7),
    1.0e-6);
  EXPECT_EQ(
    PropellantLoop<double>::from_manifold(gas, 1.5, 0.0).flow_gain(), 0.0);
}

TEST(CombustionStabilityTests, ImpossibleFeedsAndChambersAreRefused)
{
  using Loop = PropellantLoop<double>;
  EXPECT_THROW(Loop(-1.0, 0.0, 0.0), std::invalid_argument);
  EXPECT_THROW(Loop(1.0, -1.0, 0.0), std::invalid_argument);
  EXPECT_THROW(Loop(1.0, 0.0, -1.0), std::invalid_argument);
  EXPECT_THROW(Loop(nan_value, 0.0, 0.0), std::invalid_argument);
  const auto liquid = [](const LiquidFeed<double>& feed)
  {
    return Loop::liquid(feed, 0.0);
  };
  EXPECT_NO_THROW(liquid({1.0, 1.0, 1.0, 0.0, 0.0}));
  EXPECT_THROW(liquid({0.0, 1.0, 1.0, 0.0, 0.0}), std::invalid_argument);
  EXPECT_THROW(liquid({1.0, 0.0, 1.0, 0.0, 0.0}), std::invalid_argument);
  EXPECT_THROW(liquid({1.0, 1.0, 0.0, 1.0, 0.0}), std::invalid_argument);
  EXPECT_THROW(liquid({1.0, 1.0, 1.0, -0.1, 0.0}), std::invalid_argument);
  EXPECT_THROW(liquid({1.0, 1.0, 1.0, 0.0, -0.1}), std::invalid_argument);
  EXPECT_THROW(
    Loop::from_manifold(IncompressibleLiquid<double>{1100.0}, 0.0, 0.0),
    std::invalid_argument);
  const Loop loop {2.0, 0.0, 1.0e-3};
  const auto chamber = [&](const double theta, const double ratio,
    const double slope)
  {
    return ChugModel<double> {theta, ratio, slope, loop, loop};
  };
  EXPECT_THROW(chamber(0.0, 3.0, 0.0), std::invalid_argument);
  EXPECT_THROW(chamber(1.0e-3, 0.0, 0.0), std::invalid_argument);
  EXPECT_THROW(chamber(1.0e-3, 3.0, nan_value), std::invalid_argument);
  // A steep c* turns the sign of the fuel loop. The closed form then ends, the
  // count does not.
  EXPECT_THROW(
    chamber(1.0e-3, 3.0, 0.3).neutral_common_lag(), std::invalid_argument);
  EXPECT_NO_THROW(chamber(1.0e-3, 3.0, 0.3).unstable_root_count());
  EXPECT_THROW(
    chamber(1.0e-3, 3.0, 0.0).simulate(1.0, 0.5e-3, 3), std::invalid_argument);
  EXPECT_THROW(
    chamber(1.0, 3.0, 0.0).simulate(1.0, 2.0e-3, 3), std::invalid_argument);
  EXPECT_THROW(
    chamber(1.0, 3.0, 0.0).simulate(infinity, 1.0e-5, 3),
    std::invalid_argument);
  for (const double bad : {0.0, -1.0, nan_value})
  {
    EXPECT_THROW(neutral_lag_ratio(bad), std::invalid_argument);
    EXPECT_THROW(neutral_stiffness_ratio(bad), std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// Published examples and the example of the note, as extra checks
//------------------------------------------------------------------------------

TEST(CombustionStabilityTests, PublishedExamples)
{
  // NASA SP-194, section 5.5.1: r = 5.2, c* = 7920 ft/s, dc*/dr = -185 ft/s,
  // residence time 0.7 ms, fuel drop 0.8 of the chamber pressure. Printed:
  // gains 0.894 and 1.372, critical lag 1.78 ms.
  const auto model = [](const double oxidizer_stiffness)
  {
    return ChugModel<double> {
      0.7e-3, 5.2, -185.0 * 5.2 / 7920.0,
      PropellantLoop<double>{0.5 / oxidizer_stiffness, 0.0, 0.0},
      PropellantLoop<double>{0.5 / 0.8, 0.0, 0.0}};
  };
  EXPECT_NEAR(
    model(0.5).oxidizer_gain() + model(0.5).fuel_gain(), 0.894, 5.0e-4);
  EXPECT_NEAR(
    model(0.3).oxidizer_gain() + model(0.3).fuel_gain(), 1.372, 5.0e-4);
  EXPECT_FALSE(model(0.5).neutral_common_lag().has_value());
  EXPECT_NEAR(
    model(0.3).neutral_common_lag()->combustion_lag, 1.78e-3, 5.0e-6);

  // Sutton 9e, chapter 9, problem 5: a cavity of 20 mm by 20 mm behind a slot
  // of 1 mm, 6 mm of gas in it, 1050 m/s. Per metre of circumference.
  const HelmholtzResonator<double> cavity {
    1.0e-3, 6.0e-3, 4.0e-4, {1.0, 1050.0}, 1.0};
  EXPECT_NEAR(cavity.angular_frequency() / (2.0 * pi), 3411.0, 0.5);

  // Section 11 of the note: a chamber of the class of Raptor. An example, not
  // the data of an engine.
  const ChamberGeometry<double> geometry {
    ChamberGeometry<double>::from_characteristic_length(
      0.04211, 2.5, 30.0 * degree, 1.0)};
  const ConvergentNozzle<double> nozzle {ConvergentNozzle<double>::of_chamber(
    geometry, 1.1355, 1.5 * geometry.throat_radius())};
  const double speed {1254.1};
  EXPECT_NEAR(nozzle.entrance_mach(), 0.2465, 5.0e-5);
  const ModalStability<double> longitudinal {
    ModalStability<double>::longitudinal(
      geometry.cylinder_length(), speed, 0.1, nozzle, 1)};
  const CavityMode<double> tangential {CylindricalCavity<double>{
    geometry.chamber_radius(), geometry.cylinder_length(), speed}.mode(
      AcousticMode::FIRST_TANGENTIAL)};
  const ModalStability<double> transverse {
    tangential,
    ChamberFlow<double>{nozzle.entrance_mach(), 1.1355, 0.1},
    0.0};
  EXPECT_NEAR(longitudinal.angular_frequency() / (2.0 * pi), 1553.0, 1.0);
  EXPECT_NEAR(transverse.angular_frequency() / (2.0 * pi), 2008.0, 1.0);
  EXPECT_NEAR(longitudinal.damping_rate(), 1769.0, 1.0);
  EXPECT_NEAR(transverse.damping_rate(), 1028.0, 1.0);
  EXPECT_NEAR(longitudinal.minimum_interaction_index(), 1.239, 1.0e-3);
  EXPECT_NEAR(transverse.minimum_interaction_index(), 0.940, 1.0e-3);
}

TEST(CombustionStabilityTests, SinglePrecisionGivesTheSameAnswers)
{
  const PropellantLoop<float> loop {2.5f, 2.0e-4f, 1.0e-3f};
  const PropellantLoop<double> wide {2.5, 2.0e-4, 1.0e-3};
  const ChugModel<float> model {1.0e-3f, 3.0f, 0.0f, loop, loop};
  const ChugModel<double> reference {1.0e-3, 3.0, 0.0, wide, wide};
  EXPECT_EQ(model.unstable_root_count(), reference.unstable_root_count());
  const Complex root {reference.dominant_root()};
  EXPECT_NEAR(
    std::abs(Complex{model.dominant_root()} - root) / std::abs(root), 0.0,
    1.0e-3);
  const ConvergentNozzle<float> nozzle {
    1.2f, 0.2f, 0.1f, static_cast<float>(30.0 * degree), 0.1f};
  const ConvergentNozzle<double> wide_nozzle {contours[0].nozzle()};
  EXPECT_NEAR(
    std::abs(Complex{nozzle.end_condition(6000.0f, 1200.0f).admittance} -
      wide_nozzle.end_condition(6000.0, 1200.0).admittance),
    0.0,
    1.0e-4);
  EXPECT_NEAR(
    ModalStability<float>::longitudinal(1.0f, 1200.0f, 0.1f, nozzle, 1)
      .damping_rate() /
      ModalStability<double>::longitudinal(1.0, 1200.0, 0.1, wide_nozzle, 1)
        .damping_rate(),
    1.0,
    1.0e-3);
}

} // namespace LiquidRocketEngineCombustionStability
} // namespace GoogleUnitTests
