//------------------------------------------------------------------------------
/// \file IdealGas.h
/// \brief Heat capacity, enthalpy and entropy of the ideal gas from a constant,
///   powers of the temperature and ladders of energy levels.
///
/// A ladder is ln q = m ln(1 + w exp(-theta / T)): an oscillator has m = -1 and
/// w = -1, an excited electronic level m = 1 and w the ratio of the
/// degeneracies.
/// Enthalpy and entropy are zero at datum_temperature and datum_pressure, the
/// state in which a heat of formation is defined.
///
/// Derivation: documents/derivations/CryogenicPropellantProperties.md, section
/// 3. Rust twin: cosmos_propulsion::liquid_engine::propellants::ideal_gas.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_IDEAL_GAS_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_IDEAL_GAS_H

#include "Propulsion/LiquidRocketEngine/Propellants/PropellantError.h"

#include <cmath>
#include <concepts>
#include <utility>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Propellants
{

/// K. The reference temperature of heats of formation.
inline constexpr double datum_temperature {298.15};

/// Pa, one standard atmosphere.
inline constexpr double datum_pressure {101325.0};

/// One term b T^e of c_p / R, T in K.
template <std::floating_point Field = double>
struct HeatCapacityPower
{
  /// Contribution to c_p / R at 1 K.
  Field factor;
  /// Neither 0 nor -1.
  Field exponent;
};

/// One ladder of levels.
template <std::floating_point Field = double>
struct EnergyLevels
{
  Field multiplicity;
  /// Not below -1.
  Field weight;
  /// Level spacing over the Boltzmann constant, K.
  Field temperature;
};

template <std::floating_point Field = double>
class IdealGas
{
  public:

    /// \param constant The constant part of c_p / R.
    /// \throws PropellantError<Field>::InvalidConstant.
    IdealGas(
      const Field constant,
      std::vector<HeatCapacityPower<Field>> powers,
      std::vector<EnergyLevels<Field>> levels
      ):
      constant_{constant},
      powers_{std::move(powers)},
      levels_{std::move(levels)},
      enthalpy_at_datum_{static_cast<Field>(0)},
      entropy_at_datum_{static_cast<Field>(0)}
    {
      using Invalid = typename PropellantError<Field>::InvalidConstant;
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      if (!(constant > zero) || !std::isfinite(constant))
      {
        throw Invalid {"constant part of the heat capacity", constant};
      }
      for (const HeatCapacityPower<Field>& power : powers_)
      {
        if (!std::isfinite(power.factor))
        {
          throw Invalid {"factor of a heat capacity power", power.factor};
        }
        if (!std::isfinite(power.exponent) || power.exponent == zero ||
          power.exponent == -one)
        {
          throw Invalid {"exponent of a heat capacity power", power.exponent};
        }
      }
      for (const EnergyLevels<Field>& level : levels_)
      {
        if (!std::isfinite(level.multiplicity))
        {
          throw Invalid {"multiplicity of energy levels", level.multiplicity};
        }
        if (!(level.weight >= -one) || !std::isfinite(level.weight))
        {
          throw Invalid {"weight of energy levels", level.weight};
        }
        if (!(level.temperature > zero) || !std::isfinite(level.temperature))
        {
          throw Invalid {"temperature of energy levels", level.temperature};
        }
      }
      const Field datum {static_cast<Field>(datum_temperature)};
      enthalpy_at_datum_ = enthalpy_integral(datum);
      entropy_at_datum_ = entropy_integral(datum);
    }

    /// c_p / R.
    Field heat_capacity(const Field temperature) const
    {
      const Field one {static_cast<Field>(1)};
      Field sum {constant_};
      for (const HeatCapacityPower<Field>& power : powers_)
      {
        sum += power.factor * std::pow(temperature, power.exponent);
      }
      for (const EnergyLevels<Field>& level : levels_)
      {
        const Field x {level.temperature / temperature};
        const Field y {level.weight * std::exp(-x)};
        sum += level.multiplicity * x * x * y / ((one + y) * (one + y));
      }
      return sum;
    }

    /// h / R in K, zero at the datum.
    Field enthalpy(const Field temperature) const
    {
      return enthalpy_integral(temperature) - enthalpy_at_datum_;
    }

    /// s / R at the datum pressure, zero at the datum temperature.
    Field entropy(const Field temperature) const
    {
      return entropy_integral(temperature) - entropy_at_datum_;
    }

  private:

    Field enthalpy_integral(const Field temperature) const
    {
      const Field one {static_cast<Field>(1)};
      Field sum {constant_ * temperature};
      for (const HeatCapacityPower<Field>& power : powers_)
      {
        const Field raised {power.exponent + one};
        sum += power.factor * std::pow(temperature, raised) / raised;
      }
      for (const EnergyLevels<Field>& level : levels_)
      {
        const Field x {level.temperature / temperature};
        const Field y {level.weight * std::exp(-x)};
        sum += level.multiplicity * level.temperature * y / (one + y);
      }
      return sum;
    }

    Field entropy_integral(const Field temperature) const
    {
      const Field one {static_cast<Field>(1)};
      Field sum {constant_ * std::log(temperature)};
      for (const HeatCapacityPower<Field>& power : powers_)
      {
        sum += power.factor * std::pow(temperature, power.exponent) /
          power.exponent;
      }
      for (const EnergyLevels<Field>& level : levels_)
      {
        const Field x {level.temperature / temperature};
        const Field y {level.weight * std::exp(-x)};
        sum += level.multiplicity * (std::log1p(y) + x * y / (one + y));
      }
      return sum;
    }

    Field constant_;
    std::vector<HeatCapacityPower<Field>> powers_;
    std::vector<EnergyLevels<Field>> levels_;
    Field enthalpy_at_datum_;
    Field entropy_at_datum_;
};

} // namespace Propellants
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_IDEAL_GAS_H
