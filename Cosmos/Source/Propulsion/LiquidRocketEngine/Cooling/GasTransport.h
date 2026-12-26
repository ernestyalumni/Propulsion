//------------------------------------------------------------------------------
/// \file GasTransport.h
/// \brief Viscosity and frozen thermal conductivity of a burnt gas from those
///   of its species.
///
/// NASA's mixture rule, RP-1311 Eqs. 5.3 to 5.6. CEA adds measured interactions
/// of some pairs (its Eq. 5.7), which are left out here.
///
/// Derivation: documents/derivations/RegenerativeCooling.md, section 2.
/// Rust twin: cosmos_propulsion::liquid_engine::cooling::gas_transport.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_GAS_TRANSPORT_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_GAS_TRANSPORT_H

#include "Propulsion/LiquidRocketEngine/Cooling/CoolingError.h"
#include "Propulsion/LiquidRocketEngine/Cooling/GasTransportData.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Species.h"

#include <cmath>
#include <concepts>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cooling
{

/// K. The fit of hydrogen atoms, continued below its 1000 K, turns upward just
/// below 500 K.
inline constexpr double LOWEST_TRANSPORT_TEMPERATURE {500.0};

/// Upper end of the fits used, K.
inline constexpr double HIGHEST_TRANSPORT_TEMPERATURE {5000.0};

/// Mole fraction of species without data above which a gas is refused. Chosen:
/// 30 times what burnt oxygen and methane has.
inline constexpr double LARGEST_UNCOVERED_MOLE_FRACTION {0.01};

/// Pa s in a micropoise.
inline constexpr double MICROPOISE {1.0e-7};

/// W/(m K) in a microwatt/(cm K).
inline constexpr double MICROWATT_PER_CENTIMETER_KELVIN {1.0e-4};

/// Of a gas mixture.
template <std::floating_point Field = double>
struct GasTransport
{
  Field dynamic_viscosity; ///< Pa s
  /// Without the heat carried by reactions, W/(m K).
  Field frozen_thermal_conductivity;
  Field covered_mole_fraction; ///< share of the molecules that have data

  /// mu c_p / lambda. The heat capacity in J/(kg K) has to be the frozen one,
  /// because the conductivity is.
  Field frozen_prandtl_number(const Field frozen_heat_capacity) const
  {
    return dynamic_viscosity * frozen_heat_capacity /
      frozen_thermal_conductivity;
  }
};

/// The fitted property at a temperature in K, in the unit of the fit.
template <std::floating_point Field>
Field evaluate(const PropertyFit& fit, const Field temperature)
{
  const double* const coefficients {
    temperature < static_cast<Field>(fit.boundary) ? fit.low : fit.high};
  const Field a {static_cast<Field>(coefficients[0])};
  const Field b {static_cast<Field>(coefficients[1])};
  const Field c {static_cast<Field>(coefficients[2])};
  const Field d {static_cast<Field>(coefficients[3])};
  return std::exp(
    a * std::log(temperature) + (b + c / temperature) / temperature + d);
}

/// Transport properties at a temperature in K of a gas whose mole fractions
/// are in the order of Species, Eqs. (2.1) to (2.3). The pressure does not
/// matter for a dilute gas. Throws InvalidInput outside 500 to 5000 K and for
/// fractions outside [0, 1], UncoveredSpecies if too much has no data.
template <std::floating_point Field>
GasTransport<Field> gas_transport_properties(
  const Field temperature,
  const Field (&mole_fractions)[Thermochemistry::SPECIES_COUNT])
{
  using Error = CoolingError<Field>;
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  if (!(temperature >= static_cast<Field>(LOWEST_TRANSPORT_TEMPERATURE)) ||
    !(temperature <= static_cast<Field>(HIGHEST_TRANSPORT_TEMPERATURE)))
  {
    throw typename Error::InvalidInput {"gas temperature", temperature};
  }

  struct Gas
  {
    Field mole_fraction;
    Field molar_mass; // kg/mol
    Field viscosity; // Pa s
    Field conductivity; // W/(m K)
  };
  std::vector<Gas> gases {};
  gases.reserve(Thermochemistry::SPECIES_COUNT);
  Field covered {zero};
  Field total {zero};
  for (int species {0}; species < Thermochemistry::SPECIES_COUNT; ++species)
  {
    const Field x {fraction("mole fraction", mole_fractions[species])};
    total += x;
    const auto& fit = TRANSPORT_FITS[species];
    if (!fit)
    {
      continue;
    }
    covered += x;
    if (x > zero)
    {
      double molar_mass {0.0};
      for (int i {0}; i < Thermochemistry::ELEMENT_COUNT; ++i)
      {
        molar_mass += Thermochemistry::SPECIES_RECORDS[species].atoms[i] *
          Thermochemistry::ATOMIC_MASSES[i];
      }
      gases.push_back({
        x,
        static_cast<Field>(molar_mass),
        static_cast<Field>(MICROPOISE) *
          evaluate(fit->viscosity, temperature),
        static_cast<Field>(MICROWATT_PER_CENTIMETER_KELVIN) *
          evaluate(fit->conductivity, temperature)});
    }
  }
  if (!(total > zero))
  {
    throw typename Error::InvalidInput {"sum of the mole fractions", total};
  }
  const Field uncovered {one - covered / total};
  if (uncovered > static_cast<Field>(LARGEST_UNCOVERED_MOLE_FRACTION))
  {
    throw typename Error::UncoveredSpecies {uncovered};
  }

  Field viscosity {zero};
  Field conductivity {zero};
  for (std::size_t i {0}; i < gases.size(); ++i)
  {
    const Gas& of_i {gases[i]};
    Field viscous_sum {of_i.mole_fraction};
    Field thermal_sum {of_i.mole_fraction};
    for (std::size_t j {0}; j < gases.size(); ++j)
    {
      if (j == i)
      {
        continue;
      }
      const Gas& of_j {gases[j]};
      const Field m_i {of_i.molar_mass};
      const Field m_j {of_j.molar_mass};
      const Field sum {m_i + m_j};
      const Field root {one + std::sqrt(
        of_i.viscosity / of_j.viscosity * std::sqrt(m_j / m_i))};
      const Field phi {root * root / static_cast<Field>(4) *
        std::sqrt(two * m_j / sum)};
      const Field psi {phi *
        (one + static_cast<Field>(2.41) * (m_i - m_j) *
          (m_i - static_cast<Field>(0.142) * m_j) / (sum * sum))};
      viscous_sum += of_j.mole_fraction * phi;
      thermal_sum += of_j.mole_fraction * psi;
    }
    viscosity += of_i.mole_fraction * of_i.viscosity / viscous_sum;
    conductivity += of_i.mole_fraction * of_i.conductivity / thermal_sum;
  }
  return {viscosity, conductivity, covered / total};
}

} // namespace Cooling
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_GAS_TRANSPORT_H
