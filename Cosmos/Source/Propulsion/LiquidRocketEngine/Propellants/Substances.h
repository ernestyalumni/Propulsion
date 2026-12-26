//------------------------------------------------------------------------------
/// \file Substances.h
/// \brief Liquid oxygen, methane, parahydrogen and RP-1: the constants and
///   where they come from.
///
/// oxygen(), methane() and parahydrogen() hold the published reference
/// equations of state. They are what an engine calculation should use. The
/// cubic_ fluids are for gases: note section 13 gives their errors.
///
/// Derivation: documents/derivations/CryogenicPropellantProperties.md, sections
/// 3 to 8 and 11, with the source of every number.
/// Rust twin: cosmos_propulsion::liquid_engine::propellants::substances.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_SUBSTANCES_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_SUBSTANCES_H

#include "Propulsion/LiquidRocketEngine/Propellants/CompressedLiquid.h"
#include "Propulsion/LiquidRocketEngine/Propellants/FluidState.h"
#include "Propulsion/LiquidRocketEngine/Propellants/HelmholtzFluid.h"
#include "Propulsion/LiquidRocketEngine/Propellants/IdealGas.h"
#include "Propulsion/LiquidRocketEngine/Propellants/MeltingLine.h"
#include "Propulsion/LiquidRocketEngine/Propellants/PengRobinson.h"
#include "Propulsion/LiquidRocketEngine/Propellants/ResidualHelmholtz.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Transport.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <utility>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Propellants
{

template <std::floating_point Field = double>
using ReferenceFluid = HelmholtzFluid<Field, MultiparameterResidual<Field>>;

template <std::floating_point Field = double>
using CubicFluid = HelmholtzFluid<Field, PengRobinson<Field>>;

namespace Details
{

/// The numbers of a substance that its two equations of state share.
struct SubstanceConstants
{
  double critical_temperature; ///< K
  double critical_pressure; ///< Pa
  double critical_molar_density; ///< mol/m^3
  double molar_mass; ///< kg/mol
  /// J/(mol K), the one the reference equation was fitted with.
  double fitted_gas_constant;
  double triple_temperature; ///< K
  double highest_temperature; ///< K
  double highest_pressure; ///< Pa
  /// For the cubic: the vapor pressure at 0.7 T_c, and the saturated liquid at
  /// one atmosphere (note 4.3).
  double acentric_factor;
  double boiling_temperature; ///< K
  double boiling_molar_density; ///< mol/m^3
  TransportCorrelation transport;
};

/// Stewart, Jacobsen and Wagner 1991. Above 300 K the residual part is
/// extrapolated (assumption F3).
inline constexpr SubstanceConstants oxygen_constants {
  154.581,
  5.0430e6,
  13630.0,
  0.0319988,
  8.31434,
  54.361,
  1000.0,
  80.0e6,
  0.022177687,
  90.187808,
  35662.966207,
  TransportCorrelation::Oxygen};

/// Setzmann and Wagner 1991. Above 625 K extrapolated (assumption F3).
inline constexpr SubstanceConstants methane_constants {
  190.564,
  4.5992e6,
  10139.128,
  0.0160428,
  8.31451,
  90.6941,
  1000.0,
  100.0e6,
  0.011418311,
  111.667205,
  26326.811491,
  TransportCorrelation::Methane};

/// Leachman et al. 2009.
inline constexpr SubstanceConstants parahydrogen_constants {
  32.938,
  1.2858e6,
  15538.0,
  0.00201588,
  8.314472,
  13.8033,
  1000.0,
  100.0e6,
  -0.218603652,
  20.271251,
  35135.075118,
  TransportCorrelation::Parahydrogen};

/// Stewart et al. Table 4: n, d, t, l.
inline constexpr PowerTerm<double> oxygen_power_terms[] {
  {0.3983768749, 1.0, 0.0, 0},
  {-1.846157454, 1.0, 1.5, 0},
  {0.4183473197, 1.0, 2.5, 0},
  {0.02370620711, 2.0, -0.5, 0},
  {0.09771730573, 2.0, 1.5, 0},
  {0.03017891294, 2.0, 2.0, 0},
  {0.02273353212, 3.0, 0.0, 0},
  {0.01357254086, 3.0, 1.0, 0},
  {-0.04052698943, 3.0, 2.5, 0},
  {0.0005454628515, 6.0, 0.0, 0},
  {0.0005113182277, 7.0, 2.0, 0},
  {2.953466883e-07, 7.0, 5.0, 0},
  {-8.687645072e-05, 8.0, 2.0, 0},
  {-0.2127082589, 1.0, 5.0, 2},
  {0.08735941958, 1.0, 6.0, 2},
  {0.127550919, 2.0, 3.5, 2},
  {-0.09067701064, 2.0, 5.5, 2},
  {-0.03540084206, 3.0, 3.0, 2},
  {-0.03623278059, 3.0, 7.0, 2},
  {0.0132769929, 5.0, 6.0, 2},
  {-0.0003254111865, 6.0, 8.5, 2},
  {-0.008313582932, 7.0, 4.0, 2},
  {0.002124570559, 8.0, 6.5, 2},
  {-0.0008325206232, 10.0, 5.5, 2},
  {-2.626173276e-05, 2.0, 22.0, 4},
  {0.002599581482, 3.0, 11.0, 4},
  {0.009984649663, 3.0, 18.0, 4},
  {0.002199923153, 4.0, 11.0, 4},
  {-0.02591350486, 4.0, 23.0, 4},
  {-0.1259630848, 5.0, 17.0, 4},
  {0.1478355637, 5.0, 18.0, 4},
  {-0.01011251078, 5.0, 23.0, 4}};

/// First guesses from the fluid files of CoolProp 8.1.0 (note 6).
inline constexpr std::pair<double, double> oxygen_liquid_guess[] {
  {2.39853423, 0.398},
  {-0.960248973, 0.86},
  {4.60852196, 1.704},
  {-4.45990769, 2.122},
  {1.47562391, 4.266},
  {-71.130055, 18.786}};

inline constexpr std::pair<double, double> oxygen_vapor_guess[] {
  {-4.04589824, 0.311},
  {13.3515804, 0.407},
  {-13.2573949, 0.472},
  {-0.583992943, 1.701},
  {-2.39502381, 4.684},
  {-4.56106261, 16.677}};

/// Setzmann and Wagner Tables 33 and 35: n, d, t, l.
inline constexpr PowerTerm<double> methane_power_terms[] {
  {0.04367901028, 1.0, -0.5, 0},
  {0.6709236199, 1.0, 0.5, 0},
  {-1.765577859, 1.0, 1.0, 0},
  {0.8582330241, 2.0, 0.5, 0},
  {-1.206513052, 2.0, 1.0, 0},
  {0.512046722, 2.0, 1.5, 0},
  {-0.0004000010791, 2.0, 4.5, 0},
  {-0.01247842423, 3.0, 0.0, 0},
  {0.03100269701, 4.0, 1.0, 0},
  {0.001754748522, 4.0, 3.0, 0},
  {-3.171921605e-06, 8.0, 1.0, 0},
  {-2.24034684e-06, 9.0, 3.0, 0},
  {2.947056156e-07, 10.0, 3.0, 0},
  {0.1830487909, 1.0, 0.0, 1},
  {0.1511883679, 1.0, 1.0, 1},
  {-0.4289363877, 1.0, 2.0, 1},
  {0.06894002446, 2.0, 0.0, 1},
  {-0.01408313996, 4.0, 0.0, 1},
  {-0.0306305483, 5.0, 2.0, 1},
  {-0.02969906708, 6.0, 2.0, 1},
  {-0.01932040831, 1.0, 5.0, 2},
  {-0.1105739959, 2.0, 5.0, 2},
  {0.09952548995, 3.0, 5.0, 2},
  {0.008548437825, 4.0, 2.0, 2},
  {-0.06150555662, 4.0, 4.0, 2},
  {-0.04291792423, 3.0, 12.0, 3},
  {-0.0181320729, 5.0, 8.0, 3},
  {0.0344590476, 5.0, 10.0, 3},
  {-0.00238591945, 8.0, 10.0, 3},
  {-0.01159094939, 2.0, 10.0, 4},
  {0.06641693602, 3.0, 14.0, 4},
  {-0.0237154959, 4.0, 12.0, 4},
  {-0.03961624905, 4.0, 18.0, 4},
  {-0.01387292044, 4.0, 22.0, 4},
  {0.03389489599, 5.0, 18.0, 4},
  {-0.002927378753, 6.0, 14.0, 4}};

/// Setzmann and Wagner Tables 34 and 35: n, d, t, eta, epsilon, beta, gamma.
inline constexpr GaussianTerm<double> methane_gaussian_terms[] {
  {9.324799946e-05, 2.0, 2.0, 20.0, 1.0, 200.0, 1.07},
  {-6.287171518, 0.0, 0.0, 40.0, 1.0, 250.0, 1.11},
  {12.71069467, 0.0, 1.0, 40.0, 1.0, 250.0, 1.11},
  {-6.423953466, 0.0, 2.0, 40.0, 1.0, 250.0, 1.11}};

inline constexpr std::pair<double, double> methane_liquid_guess[] {
  {1.04594504, 0.309},
  {1.13748295, 0.502},
  {0.252678505, 1.402},
  {-0.15127346, 3.858},
  {11.3048431, 10.533},
  {-1807.59491, 19.547}};

/// Leachman et al. Table 5: n, d, t, l.
inline constexpr PowerTerm<double> parahydrogen_power_terms[] {
  {-7.33375, 1.0, 0.6855, 0},
  {0.01, 4.0, 1.0, 0},
  {2.60375, 1.0, 1.0, 0},
  {4.66279, 1.0, 0.489, 0},
  {0.68239, 2.0, 0.774, 0},
  {-1.47078, 2.0, 1.133, 0},
  {0.135801, 3.0, 1.386, 0},
  {-1.05327, 1.0, 1.619, 1},
  {0.328239, 3.0, 1.162, 1}};

/// Leachman et al. Tables 5 and 6, with eta and beta positive.
inline constexpr GaussianTerm<double> parahydrogen_gaussian_terms[] {
  {-0.0577833, 2.0, 3.96, 1.7437, 1.5487, 0.194, 0.8048},
  {0.0449743, 1.0, 5.276, 0.5516, 0.1785, 0.2019, 1.5248},
  {0.0703464, 3.0, 0.99, 0.0634, 1.28, 0.0301, 0.6648},
  {-0.0401766, 1.0, 6.791, 2.1341, 0.6319, 0.2383, 0.6832},
  {0.11951, 1.0, 3.19, 1.777, 1.7104, 0.3253, 1.493}};

inline constexpr std::pair<double, double> parahydrogen_liquid_guess[] {
  {2.42209314, 0.44},
  {-0.810575765, 0.833},
  {5.29244175, 4.399},
  {-801.409984, 8.501},
  {965.415839, 8.893},
  {-2288.92799, 17.08}};

inline constexpr std::pair<double, double> parahydrogen_vapor_guess[] {
  {-5.10239089, 0.533},
  {15.4726332, 1.001},
  {-25.5399381, 1.276},
  {65.897129, 1.876},
  {-53.5619227, 1.958},
  {-9.17829111, 19.379}};

template <std::floating_point Field, std::size_t N>
std::vector<PowerTerm<Field>> converted(const PowerTerm<double> (&terms)[N])
{
  std::vector<PowerTerm<Field>> result {};
  for (const PowerTerm<double>& term : terms)
  {
    result.push_back(PowerTerm<Field> {
      static_cast<Field>(term.coefficient),
      static_cast<Field>(term.density_exponent),
      static_cast<Field>(term.temperature_exponent),
      term.exponential_order});
  }
  return result;
}

template <std::floating_point Field, std::size_t N>
std::vector<GaussianTerm<Field>> converted(
  const GaussianTerm<double> (&terms)[N])
{
  std::vector<GaussianTerm<Field>> result {};
  for (const GaussianTerm<double>& term : terms)
  {
    result.push_back(GaussianTerm<Field> {
      static_cast<Field>(term.coefficient),
      static_cast<Field>(term.density_exponent),
      static_cast<Field>(term.temperature_exponent),
      static_cast<Field>(term.density_narrowness),
      static_cast<Field>(term.density_center),
      static_cast<Field>(term.temperature_narrowness),
      static_cast<Field>(term.temperature_center)});
  }
  return result;
}

template <std::floating_point Field, std::size_t N>
std::vector<std::pair<Field, Field>> converted(
  const std::pair<double, double> (&pairs)[N])
{
  std::vector<std::pair<Field, Field>> result {};
  for (const auto& [first, second] : pairs)
  {
    result.emplace_back(
      static_cast<Field>(first),
      static_cast<Field>(second));
  }
  return result;
}

/// Stewart et al. Eq. 11. The last ladder is the electronic state 1-Delta-g,
/// with 2 states over the 3 of the ground state.
template <std::floating_point Field>
IdealGas<Field> oxygen_ideal_gas()
{
  const Field one {static_cast<Field>(1)};
  return IdealGas<Field> {
    static_cast<Field>(3.50042),
    {
      {static_cast<Field>(1.06778), static_cast<Field>(-1.5)},
      {static_cast<Field>(0.166961e-7), static_cast<Field>(2)}},
    {
      {static_cast<Field>(-1.01258), -one, static_cast<Field>(2242.45)},
      {
        static_cast<Field>(0.944365),
        static_cast<Field>(2) / static_cast<Field>(3),
        static_cast<Field>(11580.4)}}};
}

/// An ideal gas of oscillators: a constant, and pairs of a multiplicity and a
/// temperature in K.
template <std::floating_point Field, std::size_t N>
IdealGas<Field> oscillators(
  const double constant,
  const std::pair<double, double> (&terms)[N])
{
  std::vector<EnergyLevels<Field>> levels {};
  for (const auto& [multiplicity, temperature] : terms)
  {
    levels.push_back(EnergyLevels<Field> {
      static_cast<Field>(multiplicity),
      static_cast<Field>(-1),
      static_cast<Field>(temperature)});
  }
  return IdealGas<Field> {
    static_cast<Field>(constant),
    {},
    std::move(levels)};
}

/// Setzmann and Wagner Table 27.
template <std::floating_point Field>
IdealGas<Field> methane_ideal_gas()
{
  return oscillators<Field>(
    4.0016,
    {
      {-0.008449, 648.0},
      {-4.6942, 1957.0},
      {-3.4865, 3895.0},
      {-1.6572, 5705.0},
      {-1.4115, 15080.0}});
}

/// Leachman et al. Table 4. The first five terms are a fit to the rotational
/// levels; only their sum has a meaning.
template <std::floating_point Field>
IdealGas<Field> parahydrogen_ideal_gas()
{
  return oscillators<Field>(
    2.5,
    {
      {-4.30256, 499.0},
      {-13.0289, 826.5},
      {47.7365, 970.8},
      {-50.0013, 1166.2},
      {18.6261, 1341.4},
      {-0.993973, 5395.0},
      {-0.536078, 10185.0}});
}

/// Younglove 1982, as quoted by CoolProp 8.1.0. There the form is
/// p_0 + a ((T / T_0)^c - 1); the offset here is p_0 - a.
template <std::floating_point Field>
MeltingLine<Field> oxygen_melting_line()
{
  return MeltingLine<Field> {{MeltingSegment<Field> {
    static_cast<Field>(0),
    static_cast<Field>(-267226854.0),
    static_cast<Field>(1),
    {{static_cast<Field>(227606.348), static_cast<Field>(1.769)}}}}};
}

/// Setzmann and Wagner Eq. 3.7.
template <std::floating_point Field>
MeltingLine<Field> methane_melting_line()
{
  constexpr double triple_pressure {11696.0};
  constexpr double first {24756.8};
  constexpr double second {-7366.02};
  return MeltingLine<Field> {{MeltingSegment<Field> {
    static_cast<Field>(0),
    static_cast<Field>(triple_pressure * (1.0 - first - second)),
    static_cast<Field>(methane_constants.triple_temperature),
    {
      {static_cast<Field>(triple_pressure * first), static_cast<Field>(1.85)},
      {
        static_cast<Field>(triple_pressure * second),
        static_cast<Field>(2.1)}}}}};
}

/// Younglove 1982, as quoted by CoolProp 8.1.0, with the offsets as for oxygen.
template <std::floating_point Field>
MeltingLine<Field> parahydrogen_melting_line()
{
  return MeltingLine<Field> {{
    MeltingSegment<Field> {
      static_cast<Field>(0),
      static_cast<Field>(-21281484.395),
      static_cast<Field>(1),
      {{static_cast<Field>(125746.643), static_cast<Field>(1.955)}}},
    MeltingSegment<Field> {
      static_cast<Field>(22),
      static_cast<Field>(-26528911.5),
      static_cast<Field>(1),
      {{static_cast<Field>(248578.596), static_cast<Field>(1.764739)}}}}};
}

template <std::floating_point Field>
MultiparameterResidual<Field> reference_equation(
  const SubstanceConstants& constants,
  std::vector<PowerTerm<Field>> power_terms,
  std::vector<GaussianTerm<Field>> gaussian_terms,
  SaturationGuess<Field> guess)
{
  return MultiparameterResidual<Field> {
    static_cast<Field>(constants.critical_temperature),
    static_cast<Field>(constants.critical_pressure),
    static_cast<Field>(constants.critical_molar_density),
    static_cast<Field>(constants.fitted_gas_constant),
    std::move(power_terms),
    std::move(gaussian_terms),
    std::move(guess)};
}

template <std::floating_point Field>
PengRobinson<Field> cubic_equation(const SubstanceConstants& constants)
{
  return PengRobinson<Field>::matching_liquid_density(
    static_cast<Field>(constants.critical_temperature),
    static_cast<Field>(constants.critical_pressure),
    static_cast<Field>(constants.acentric_factor),
    static_cast<Field>(constants.boiling_temperature),
    static_cast<Field>(datum_pressure),
    static_cast<Field>(constants.boiling_molar_density));
}

template <std::floating_point Field, ResidualHelmholtz<Field> Residual>
HelmholtzFluid<Field, Residual> fluid(
  const SubstanceConstants& constants,
  Residual residual,
  IdealGas<Field> ideal_gas,
  MeltingLine<Field> melting_line)
{
  return HelmholtzFluid<Field, Residual> {
    std::move(residual),
    std::move(ideal_gas),
    std::move(melting_line),
    constants.transport,
    static_cast<Field>(constants.molar_mass),
    FluidLimits<Field> {
      static_cast<Field>(constants.triple_temperature),
      static_cast<Field>(constants.highest_temperature),
      static_cast<Field>(constants.highest_pressure)}};
}

} // namespace Details

/// 54.361 to 1000 K, to 80 MPa.
template <std::floating_point Field = double>
ReferenceFluid<Field> oxygen()
{
  using namespace Details;
  return fluid<Field>(
    oxygen_constants,
    reference_equation<Field>(
      oxygen_constants,
      converted<Field>(oxygen_power_terms),
      {},
      {converted<Field>(oxygen_liquid_guess),
        converted<Field>(oxygen_vapor_guess)}),
    oxygen_ideal_gas<Field>(),
    oxygen_melting_line<Field>());
}

/// 90.6941 to 1000 K, to 100 MPa. Decomposition is not modeled.
template <std::floating_point Field = double>
ReferenceFluid<Field> methane()
{
  using namespace Details;
  return fluid<Field>(
    methane_constants,
    reference_equation<Field>(
      methane_constants,
      converted<Field>(methane_power_terms),
      converted<Field>(methane_gaussian_terms),
      {converted<Field>(methane_liquid_guess),
        converted<Field>(methane_vapor_guess)}),
    methane_ideal_gas<Field>(),
    methane_melting_line<Field>());
}

/// 13.8033 to 1000 K, to 100 MPa. Liquid hydrogen in storage is parahydrogen
/// (Sutton 9e section 7.3), and it stays so up to the injector (assumption F2).
template <std::floating_point Field = double>
ReferenceFluid<Field> parahydrogen()
{
  using namespace Details;
  return fluid<Field>(
    parahydrogen_constants,
    reference_equation<Field>(
      parahydrogen_constants,
      converted<Field>(parahydrogen_power_terms),
      converted<Field>(parahydrogen_gaussian_terms),
      {converted<Field>(parahydrogen_liquid_guess),
        converted<Field>(parahydrogen_vapor_guess)}),
    parahydrogen_ideal_gas<Field>(),
    parahydrogen_melting_line<Field>());
}

/// Oxygen with the translated Peng-Robinson equation. For gases: in the liquid
/// its speed of sound is up to 47 percent wrong.
template <std::floating_point Field = double>
CubicFluid<Field> cubic_oxygen()
{
  using namespace Details;
  return fluid<Field>(
    oxygen_constants,
    cubic_equation<Field>(oxygen_constants),
    oxygen_ideal_gas<Field>(),
    oxygen_melting_line<Field>());
}

/// Methane with the translated Peng-Robinson equation. For gases, and within 2
/// percent in density above 300 K.
template <std::floating_point Field = double>
CubicFluid<Field> cubic_methane()
{
  using namespace Details;
  return fluid<Field>(
    methane_constants,
    cubic_equation<Field>(methane_constants),
    methane_ideal_gas<Field>(),
    methane_melting_line<Field>());
}

/// Parahydrogen with the translated Peng-Robinson equation. For gases only.
template <std::floating_point Field = double>
CubicFluid<Field> cubic_parahydrogen()
{
  using namespace Details;
  return fluid<Field>(
    parahydrogen_constants,
    cubic_equation<Field>(parahydrogen_constants),
    parahydrogen_ideal_gas<Field>(),
    parahydrogen_melting_line<Field>());
}

/// RP-1, liquid only, 250 to 490 K, to 100 MPa.
///
/// Density: Outcalt et al. 2009, whose Table 7 has its labels shifted by one
/// row. Two of its properties are ESTIMATES: the heat capacity at low pressure
/// is a general equation for petroleum oils (NBS Misc. Publ. 97, Eq. 5, note
/// 11.3), and the vapor pressure is a line through the two points of Sutton 9e
/// Table 7-1 (note 11.4).
template <std::floating_point Field = double>
CompressedLiquid<Field> rocket_propellant_1()
{
  constexpr double megapascal {1.0e6};
  constexpr double kelvin_at_ice_point {273.15};
  constexpr double density_scale {287.67129};
  constexpr double density_base {0.53365016};
  constexpr double density_temperature {574.26284};
  constexpr double density_exponent {0.62886640};
  // J/(kg K) in 1 Btu/(lb degF).
  constexpr double heat_capacity_unit {4186.8};
  // The density at 60 degF over that of water there, 999.016 kg/m^3.
  constexpr double specific_gravity {0.8087934};
  // (0.388 + 0.00045 t) with t = 1.8 T - 459.67.
  constexpr double heat_capacity_constant {0.1811485};
  constexpr double heat_capacity_slope {0.00081};
  const double unit {heat_capacity_unit / std::sqrt(specific_gravity)};
  return CompressedLiquid<Field> {CompressedLiquidConstants<Field> {
    static_cast<Field>(density_scale),
    static_cast<Field>(density_base),
    static_cast<Field>(density_temperature),
    static_cast<Field>(density_exponent),
    static_cast<Field>(0.07963578),
    {
      static_cast<Field>(320.02684 * megapascal),
      static_cast<Field>(-285.51955 * megapascal / kelvin_at_ice_point),
      static_cast<Field>(
        66.06879 * megapascal / (kelvin_at_ice_point * kelvin_at_ice_point))},
    static_cast<Field>(0.083 * megapascal),
    {
      static_cast<Field>(unit * heat_capacity_constant),
      static_cast<Field>(unit * heat_capacity_slope)},
    static_cast<Field>(datum_temperature),
    {static_cast<Field>(20.814626), static_cast<Field>(4545.521)},
    FluidLimits<Field> {
      static_cast<Field>(250),
      static_cast<Field>(490),
      static_cast<Field>(100.0 * megapascal)}}};
}

} // namespace Propellants
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_SUBSTANCES_H
