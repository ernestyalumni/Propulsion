//------------------------------------------------------------------------------
/// \file Transport.h
/// \brief Viscosity and thermal conductivity as functions of temperature and
///   density, one published correlation per fluid.
///
/// Each has a dilute-gas part from kinetic theory and a residual part in the
/// density; the conductivity also has the critical enhancement. Being functions
/// of temperature and density they are continuous where a supercritical coolant
/// passes from liquid-like to gas-like.
///
/// Arguments: K, mol/m^3 (RP-1: Pa). Results: Pa s, W/(m K).
///
/// Derivation: documents/derivations/CryogenicPropellantProperties.md, section
/// 12, with the sources of every coefficient and their uncertainties.
/// Rust twin: cosmos_propulsion::liquid_engine::propellants::transport.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_TRANSPORT_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_TRANSPORT_H

#include "Propulsion/LiquidRocketEngine/Propellants/FluidState.h"
#include "Propulsion/LiquidRocketEngine/Propellants/IdealGas.h"
#include "Propulsion/LiquidRocketEngine/Propellants/ResidualHelmholtz.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <utility>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Propellants
{

/// J/K and 1/mol, exact in the SI of 2019.
inline constexpr double boltzmann_constant_si {1.380649e-23};
inline constexpr double avogadro_constant_si {6.02214076e23};

/// Which set of correlations a fluid uses.
enum class TransportCorrelation
{
  /// Lemmon and Jacobsen 2004.
  Oxygen,
  /// Viscosity of Sotiriadou et al. 2025, conductivity of Friend et al. 1989.
  Methane,
  /// Muzny et al. 2013 with the erratum of 2022, Assael et al. 2011.
  Parahydrogen
};

/// First guess of the density of saturated methane vapor, note section 6. The
/// conductivity of the vapor needs that density.
inline constexpr std::pair<double, double> methane_vapor_guess[] {
  {-3.258091, 0.392},
  {24.2789937, 0.606},
  {-25.2564024, 0.631},
  {-0.174940672, 1.024},
  {0.337520972, 2.03},
  {-2.30996998, 4.077}};

namespace Details
{

inline constexpr double micro {1.0e-6};
inline constexpr double milli {1.0e-3};
inline constexpr double nanometer {1.0e-9};

/// Critical constants by which the correlations reduce T and rho: K, mol/m^3.
inline constexpr double oxygen_critical_temperature {154.581};
inline constexpr double oxygen_critical_density {13630.0};
inline constexpr double methane_critical_temperature {190.564};
inline constexpr double methane_critical_density {10139.128};
inline constexpr double friend_critical_temperature {190.551};
inline constexpr double friend_critical_density {10139.0};
inline constexpr double parahydrogen_critical_temperature {32.938};
/// kg/m^3
inline constexpr double parahydrogen_critical_mass_density {31.32274344};
inline constexpr double hydrogen_molar_mass {2.01588e-3};

/// c[0] + c[1] x + c[2] x^2 + ...
template <std::floating_point Field, std::size_t N>
Field polynomial(const double (&coefficients)[N], const Field x)
{
  Field sum {static_cast<Field>(0)};
  for (std::size_t i {N}; i-- > 0;)
  {
    sum = sum * x + static_cast<Field>(coefficients[i]);
  }
  return sum;
}

/// N tau^t delta^d exp(-delta^l), without the exponential where l = 0.
struct TransportTerm
{
  double coefficient;
  double temperature_exponent;
  double density_exponent;
  unsigned int exponential_order;
};

template <std::floating_point Field, std::size_t N>
Field sum_of_transport_terms(
  const TransportTerm (&terms)[N],
  const Field tau,
  const Field delta)
{
  Field sum {static_cast<Field>(0)};
  for (const TransportTerm& term : terms)
  {
    const Field damping {
      term.exponential_order == 0 ?
        static_cast<Field>(1) :
        std::exp(-integer_power(delta, term.exponential_order))};
    sum += static_cast<Field>(term.coefficient) *
      std::pow(tau, static_cast<Field>(term.temperature_exponent)) *
      std::pow(delta, static_cast<Field>(term.density_exponent)) * damping;
  }
  return sum;
}

/// N_A sigma^3 in m^3/mol for sigma in nm.
template <std::floating_point Field>
Field molar_collision_volume(const double diameter)
{
  const Field sigma {static_cast<Field>(diameter)};
  // 1 nm^3 is 1e-27 m^3; the product with N_A fits single precision.
  return static_cast<Field>(
    avogadro_constant_si * nanometer * nanometer * nanometer) *
    sigma * sigma * sigma;
}

/// Viscosity of dilute oxygen, micropascal seconds.
template <std::floating_point Field>
Field dilute_oxygen_viscosity(const Field temperature)
{
  static constexpr double collision[] {
    0.431, -0.4623, 0.08406, 0.005341, -0.00331};
  const Field sigma {static_cast<Field>(0.3428)};
  const Field molar_mass {static_cast<Field>(31.9988)};
  const Field reduced {temperature / static_cast<Field>(118.5)};
  const Field integral {std::exp(polynomial(collision, std::log(reduced)))};
  return static_cast<Field>(0.0266958) * std::sqrt(molar_mass * temperature) /
    (sigma * sigma * integral);
}

} // namespace Details

/// Lemmon and Jacobsen 2004.
template <std::floating_point Field>
Field oxygen_viscosity(const Field temperature, const Field molar_density)
{
  using namespace Details;
  static constexpr TransportTerm residual[] {
    {17.67, 0.05, 1.0, 0},
    {0.4042, 0.0, 5.0, 0},
    {0.0001077, 2.10, 12.0, 0},
    {0.3510, 0.0, 8.0, 1},
    {-13.67, 0.5, 1.0, 2}};
  const Field tau {
    static_cast<Field>(oxygen_critical_temperature) / temperature};
  const Field delta {
    molar_density / static_cast<Field>(oxygen_critical_density)};
  return static_cast<Field>(micro) *
    (dilute_oxygen_viscosity(temperature) +
      sum_of_transport_terms(residual, tau, delta));
}

/// Without the critical enhancement. Lemmon and Jacobsen 2004.
template <std::floating_point Field>
Field oxygen_background_conductivity(
  const Field temperature,
  const Field molar_density)
{
  using namespace Details;
  static constexpr TransportTerm residual[] {
    {15.31, 0.0, 1.0, 0},
    {8.898, 0.0, 3.0, 0},
    {-0.7336, 0.3, 4.0, 0},
    {6.728, 4.3, 5.0, 2},
    {-4.374, 0.5, 7.0, 2},
    {-0.4747, 1.8, 10.0, 2}};
  const Field tau {
    static_cast<Field>(oxygen_critical_temperature) / temperature};
  const Field delta {
    molar_density / static_cast<Field>(oxygen_critical_density)};
  const Field dilute {
    static_cast<Field>(1.036) * dilute_oxygen_viscosity(temperature) +
    static_cast<Field>(6.283) * std::pow(tau, static_cast<Field>(-0.9)) -
    static_cast<Field>(4.262) * std::pow(tau, static_cast<Field>(-0.6))};
  return static_cast<Field>(milli) *
    (dilute + sum_of_transport_terms(residual, tau, delta));
}

/// Sotiriadou et al. 2025.
template <std::floating_point Field>
Field methane_viscosity(const Field temperature, const Field molar_density)
{
  using namespace Details;
  // The polynomial in ln(T / 298.15 K) has no constant term.
  static constexpr double dilute[] {
    0.0,
    0.873963,
    -0.117213,
    3.29256e-4,
    0.0265091,
    -0.00911659,
    -0.00165050,
    0.001788860,
    -3.38860e-4};
  // In powers of T*^(-1/4).
  static constexpr double virial[] {
    -19.572881,
    219.73999,
    -1015.3226,
    2471.01251,
    -3375.1717,
    2491.6597,
    -787.26086};
  static constexpr double liquid[] {
    0.0, 1.653650300856, 4.2185350152, -2.84630784, 0.77532};

  const Field at_zero_density {
    static_cast<Field>(11.0631) * std::exp(polynomial(
      dilute,
      std::log(temperature / static_cast<Field>(298.15))))};

  const Field reduced {temperature / static_cast<Field>(112.2)};
  const Field second_virial {
    polynomial(virial, std::pow(reduced, static_cast<Field>(-0.25))) +
    static_cast<Field>(14.085455) *
      std::pow(reduced, static_cast<Field>(-2.5)) -
    static_cast<Field>(0.34664158) *
      std::pow(reduced, static_cast<Field>(-5.5))};
  const Field first_order {
    at_zero_density * second_virial * molar_collision_volume<Field>(0.4115) *
      molar_density};

  const Field t {
    temperature / static_cast<Field>(methane_critical_temperature)};
  const Field r {
    molar_density / static_cast<Field>(methane_critical_density)};
  const Field pole {
    r * r * (static_cast<Field>(0.293514) + static_cast<Field>(0.923) * r) /
      (static_cast<Field>(2.57) + t - r)};
  const Field smooth {
    (static_cast<Field>(0.513) + std::pow(t, static_cast<Field>(-1.48))) *
      polynomial(liquid, r)};
  const Field two_thirds {static_cast<Field>(2) / static_cast<Field>(3)};
  const Field residual {
    std::pow(r, two_thirds) * std::sqrt(t) * (pole + smooth)};
  return static_cast<Field>(micro) *
    (at_zero_density + first_order + residual);
}

/// Without the critical enhancement. Friend, Ely and Ingham 1989.
/// \param ideal_heat_capacity c_p / R of the ideal gas.
template <std::floating_point Field>
Field methane_background_conductivity(
  const Field temperature,
  const Field molar_density,
  const Field ideal_heat_capacity)
{
  using namespace Details;
  // In powers of t^(1/3), times t^(-1).
  static constexpr double viscosity[] {
    -3.0328138281,
    16.918880086,
    -37.189364917,
    41.288861858,
    -24.615921140,
    8.9488430959,
    -1.8739245042,
    0.20966101390,
    -0.0096570437074};
  struct ResidualTerm
  {
    double coefficient;
    double density_exponent;
    double temperature_exponent;
  };
  static constexpr ResidualTerm residual[] {
    {2.4149207, 1.0, 0.0},
    {0.55166331, 3.0, 0.0},
    {-0.52837734, 4.0, 0.0},
    {0.073809553, 4.0, 1.0},
    {0.24465507, 5.0, 0.0},
    {-0.047613626, 5.0, 1.0}};
  const Field one {static_cast<Field>(1)};
  const Field t {temperature / static_cast<Field>(174.0)};
  const Field dilute_viscosity {
    static_cast<Field>(10.50) * std::sqrt(t) *
      polynomial(viscosity, std::cbrt(t)) / t};
  const Field factor {
    static_cast<Field>(1.458850) - static_cast<Field>(0.4377162) / t};
  const Field dilute {
    static_cast<Field>(0.51826) * dilute_viscosity *
      (static_cast<Field>(3.75) +
        factor * (ideal_heat_capacity - static_cast<Field>(2.5)))};

  const Field tau {
    static_cast<Field>(friend_critical_temperature) / temperature};
  const Field delta {
    molar_density / static_cast<Field>(friend_critical_density)};
  Field sum {static_cast<Field>(0)};
  for (const ResidualTerm& term : residual)
  {
    sum += static_cast<Field>(term.coefficient) *
      std::pow(delta, static_cast<Field>(term.density_exponent)) *
      std::pow(tau, static_cast<Field>(term.temperature_exponent));
  }
  Field vapor {one};
  if (tau > one && delta < one)
  {
    // The density of the saturated vapor at this temperature, reduced.
    const Field critical {static_cast<Field>(methane_critical_temperature)};
    const Field theta {one - temperature / critical};
    Field exponent {static_cast<Field>(0)};
    for (const auto& [m, q] : methane_vapor_guess)
    {
      exponent += static_cast<Field>(m) *
        std::pow(theta, static_cast<Field>(q));
    }
    vapor = static_cast<Field>(methane_critical_density) *
      std::exp(critical / temperature * exponent) /
      static_cast<Field>(friend_critical_density);
  }
  sum += static_cast<Field>(1.5554612) * delta * delta / vapor;
  return static_cast<Field>(milli) *
    (dilute + static_cast<Field>(6.29638) * sum);
}

/// The critical enhancement of the conductivity of methane, W/(m K).
/// \param viscosity Pa s.
template <std::floating_point Field, ResidualHelmholtz<Field> Residual>
Field methane_enhancement(
  const Residual& residual,
  const Field temperature,
  const Field molar_density,
  const Field viscosity)
{
  using namespace Details;
  const Field one {static_cast<Field>(1)};
  const ResidualProducts<Field> a {
    residual.products(temperature, molar_density)};
  const Field tau {
    static_cast<Field>(friend_critical_temperature) / temperature};
  const Field delta {
    molar_density / static_cast<Field>(friend_critical_density)};
  const Field susceptibility {
    static_cast<Field>(0.28631) * delta * tau / a.pressure_density_slope()};
  const Field slope {a.pressure_temperature_slope()};
  const Field away {one - delta};
  const Field damping {std::exp(
    -(static_cast<Field>(2.646) * std::sqrt(std::abs(one - one / tau)) +
      static_cast<Field>(2.678) * away * away -
      static_cast<Field>(0.637) * away))};
  return static_cast<Field>(milli) * static_cast<Field>(91.855) /
    (viscosity / static_cast<Field>(micro) * tau * tau) * slope * slope *
    std::pow(susceptibility, static_cast<Field>(0.4681)) * damping;
}

/// Muzny, Huber and Kazakov 2013 with the erratum of 2022, for normal
/// hydrogen. At one temperature and density that of parahydrogen is taken to be
/// the same (assumption F4).
template <std::floating_point Field>
Field hydrogen_viscosity(const Field temperature, const Field molar_density)
{
  using namespace Details;
  static constexpr double collision[] {
    0.209630, -0.455274, 0.143602, -0.0335325, 0.00276981};
  // In powers of 1 / T*.
  static constexpr double virial[] {
    -0.1870, 2.4871, 3.7151, -11.0972, 9.0965, -3.8292, 0.5166};
  const Field sigma {static_cast<Field>(0.297)};
  const Field molar_mass {static_cast<Field>(2.01588)};
  const Field reduced {temperature / static_cast<Field>(30.41)};
  const Field at_zero_density {
    static_cast<Field>(0.021357) * std::sqrt(molar_mass * temperature) /
      (sigma * sigma * std::exp(polynomial(collision, std::log(reduced))))};
  const Field first_order {
    at_zero_density *
      polynomial(virial, static_cast<Field>(1) / reduced) *
      molar_collision_volume<Field>(0.297) * molar_density};

  const Field t {temperature / static_cast<Field>(33.145)};
  const Field r {
    molar_density * static_cast<Field>(hydrogen_molar_mass) /
      static_cast<Field>(90.909090909)};
  const Field r2 {r * r};
  const Field residual {
    static_cast<Field>(6.43449673) * r2 * std::exp(
      static_cast<Field>(0.0456334068) * t +
      static_cast<Field>(0.232797868) / t +
      static_cast<Field>(0.958326120) * r2 /
        (static_cast<Field>(0.127941189) + t) +
      static_cast<Field>(0.363576595) * r2 * r2 * r2)};
  return static_cast<Field>(micro) * (at_zero_density + first_order + residual);
}

/// Without the critical enhancement. Assael et al. 2011.
template <std::floating_point Field>
Field parahydrogen_background_conductivity(
  const Field temperature,
  const Field molar_density)
{
  using namespace Details;
  static constexpr double numerator[] {
    -1.245,
    310.212,
    -331.004,
    246.016,
    -65.781,
    10.826,
    -0.519659,
    0.0143979};
  static constexpr double denominator[] {
    14230.4, -19392.2, 15837.9, -4818.12, 728.639, -35.7365, 1.0};
  static constexpr double constant[] {
    0.0, 0.0265975, -0.00133826, 0.0130219, -0.00567678, -9.2338e-5};
  static constexpr double linear[] {
    0.0, -0.00121727, 0.00366663, 0.00388715, -0.00921055, 0.00400723};
  const Field theta {
    temperature / static_cast<Field>(parahydrogen_critical_temperature)};
  const Field r {
    molar_density * static_cast<Field>(hydrogen_molar_mass) /
      static_cast<Field>(parahydrogen_critical_mass_density)};
  return polynomial(numerator, theta) / polynomial(denominator, theta) +
    polynomial(constant, r) + theta * polynomial(linear, r);
}

/// The fluid-specific constants of the enhancement of Olchowy and Sengers.
struct CriticalEnhancement
{
  /// Gamma
  double susceptibility_amplitude;
  /// xi_0, nm
  double correlation_length_amplitude;
  /// 1 / q_D, nm
  double cutoff_length;
  /// Where the enhancement is taken to have died out, K.
  double reference_temperature;
  /// mol/m^3
  double critical_molar_density;
};

inline constexpr CriticalEnhancement oxygen_enhancement {
  0.055, 0.24, 0.51, 309.162, Details::oxygen_critical_density};

inline constexpr CriticalEnhancement parahydrogen_enhancement {
  0.052,
  0.15,
  0.50,
  49.407,
  Details::parahydrogen_critical_mass_density / Details::hydrogen_molar_mass};

/// The simplified crossover model of Olchowy and Sengers, W/(m K) (note 12.4).
/// \param isochoric_heat_capacity Molar, J/(mol K); so is the other.
/// \param viscosity Pa s.
template <std::floating_point Field, ResidualHelmholtz<Field> Residual>
Field critical_enhancement(
  const CriticalEnhancement& constants,
  const Residual& residual,
  const Field temperature,
  const Field molar_density,
  const Field isochoric_heat_capacity,
  const Field isobaric_heat_capacity,
  const Field viscosity)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const Field pi {std::numbers::pi_v<Field>};
  // Universal: R_0, nu, gamma.
  const Field amplitude {static_cast<Field>(1.01)};
  const Field exponent {static_cast<Field>(0.63 / 1.2415)};
  const Field critical_density {
    static_cast<Field>(constants.critical_molar_density)};
  const auto susceptibility = [&](const Field t)
  {
    const Field slope {
      residual.gas_constant() * t *
        residual.products(t, molar_density).pressure_density_slope()};
    return residual.critical_pressure() * molar_density /
      (critical_density * critical_density * slope);
  };
  const Field reference {static_cast<Field>(constants.reference_temperature)};
  const Field excess {
    susceptibility(temperature) -
    reference / temperature * susceptibility(reference)};
  if (!(excess > zero))
  {
    return zero;
  }
  // Lengths in nm.
  const Field correlation_length {
    static_cast<Field>(constants.correlation_length_amplitude) * std::pow(
      excess / static_cast<Field>(constants.susceptibility_amplitude),
      exponent)};
  const Field y {
    correlation_length / static_cast<Field>(constants.cutoff_length)};
  const Field ratio {isochoric_heat_capacity / isobaric_heat_capacity};
  const Field dilution {y * critical_density / molar_density};
  const Field crossover {
    (one - ratio) * std::atan(y) + ratio * y -
    (one - std::exp(
      -one / (one / y + dilution * dilution / static_cast<Field>(3))))};
  // k_B / (1 nm) fits single precision, k_B times 1 K barely does.
  const Field boltzmann {
    static_cast<Field>(boltzmann_constant_si / Details::nanometer)};
  return molar_density * isobaric_heat_capacity * amplitude * boltzmann *
    temperature /
    (static_cast<Field>(6) * pi * viscosity * correlation_length) *
    static_cast<Field>(2) / pi * crossover;
}

/// Viscosity and conductivity of a state of a fluid with this correlation.
template <std::floating_point Field, ResidualHelmholtz<Field> Residual>
TransportProperties<Field> transport_properties(
  const TransportCorrelation correlation,
  const Residual& residual,
  const IdealGas<Field>& ideal_gas,
  const Field molar_mass,
  const FluidState<Field>& state)
{
  const Field temperature {state.temperature};
  const Field molar_density {state.density / molar_mass};
  const Field isochoric {state.isochoric_heat_capacity * molar_mass};
  const Field isobaric {state.isobaric_heat_capacity * molar_mass};
  switch (correlation)
  {
    case TransportCorrelation::Oxygen:
    {
      const Field viscosity {oxygen_viscosity(temperature, molar_density)};
      return TransportProperties<Field> {
        viscosity,
        oxygen_background_conductivity(temperature, molar_density) +
          critical_enhancement(
            oxygen_enhancement,
            residual,
            temperature,
            molar_density,
            isochoric,
            isobaric,
            viscosity)};
    }
    case TransportCorrelation::Methane:
    {
      const Field viscosity {methane_viscosity(temperature, molar_density)};
      return TransportProperties<Field> {
        viscosity,
        methane_background_conductivity(
          temperature,
          molar_density,
          ideal_gas.heat_capacity(temperature)) +
          methane_enhancement(
            residual,
            temperature,
            molar_density,
            viscosity)};
    }
    case TransportCorrelation::Parahydrogen:
    {
      const Field viscosity {hydrogen_viscosity(temperature, molar_density)};
      return TransportProperties<Field> {
        viscosity,
        parahydrogen_background_conductivity(temperature, molar_density) +
          critical_enhancement(
            parahydrogen_enhancement,
            residual,
            temperature,
            molar_density,
            isochoric,
            isobaric,
            viscosity)};
    }
  }
  throw typename PropellantError<Field>::InvalidArgument {
    "transport correlation",
    static_cast<Field>(static_cast<int>(correlation))};
}

/// Outcalt et al. 2009 at the reference pressure, times a dependence on
/// pressure that is fitted in note 12.5 to NISTIR 6646, Table 12.
/// \param reference_density kg/m^3, at this temperature and reference_pressure.
template <std::floating_point Field>
Field rocket_propellant_1_viscosity(
  const Field temperature,
  const Field pressure,
  const Field reference_density,
  const Field reference_pressure)
{
  const Field reduced {temperature / static_cast<Field>(273.15)};
  // mm^2/s = 1e-6 m^2/s
  const Field kinematic {std::exp(
    static_cast<Field>(2.17038) /
      (reduced - static_cast<Field>(0.424087)) -
    static_cast<Field>(2.56715))};
  const Field rise {
    static_cast<Field>(0.010972) - static_cast<Field>(0.001196) *
      (temperature - static_cast<Field>(300)) / static_cast<Field>(100)};
  const Field megapascals {
    (pressure - reference_pressure) * static_cast<Field>(Details::micro)};
  return static_cast<Field>(Details::micro) * kinematic * reference_density *
    std::exp(rise * megapascals);
}

/// Fitted in note 12.5 to NISTIR 6646, Table 10.
template <std::floating_point Field>
Field rocket_propellant_1_conductivity(
  const Field temperature,
  const Field pressure)
{
  const Field reduced {temperature / static_cast<Field>(293.15)};
  const Field megapascals {pressure * static_cast<Field>(Details::micro)};
  return static_cast<Field>(0.11465) *
    std::pow(reduced, static_cast<Field>(-0.7066)) *
    (static_cast<Field>(1) + static_cast<Field>(0.0024387) * megapascals *
      std::pow(reduced, static_cast<Field>(1.531)));
}

} // namespace Propellants
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_TRANSPORT_H
