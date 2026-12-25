//------------------------------------------------------------------------------
/// \file Gas.h
/// \brief A thermally perfect gas mixture: equation of state, heat-capacity
///   ratio with optional molecular vibration, speed of sound, Sutherland
///   viscosity, and mean free path.
///
/// Derivation: documents/derivations/PlanetaryAtmospheres.md, section 3.
/// Speed of sound, viscosity and mean free path are U.S. Standard Atmosphere
/// 1976, Eqs. (50), (51) and (47).
///
/// The gas constant and the Avogadro constant are arguments. A standard
/// atmosphere is reproduced only with the constants it was made with, and those
/// of 1976 differ from today's in the fifth digit.
///
/// Rust twin: cosmos_atmosphere::gas.
//------------------------------------------------------------------------------
#ifndef ATMOSPHERE_GAS_H
#define ATMOSPHERE_GAS_H

#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>

namespace Atmosphere
{

/// CODATA 2018, exact since the 2019 definition of the SI, J/(mol K).
inline constexpr double molar_gas_constant {8.31446261815324};
/// CODATA 2018, exact, 1/mol.
inline constexpr double avogadro_constant {6.02214076e23};

inline constexpr int maximum_vibrational_modes {4};

/// A molar gas constant or an Avogadro constant farther than this from today's
/// value, relatively, is in the wrong unit: per kilomole is a factor of 1000.
inline constexpr double constant_unit_tolerance {1.0e-3};
/// Mole fractions that add up to anything farther from 1 miss a gas, or are
/// percentages.
inline constexpr double mole_fraction_sum_tolerance {1.0e-3};
/// No gas has a molar mass of 1 kg/mol: a larger number is in g/mol.
inline constexpr double maximum_molar_mass {1.0};
/// No molecule of an atmosphere is 10 nm across: a larger number is in
/// nanometres or angstroms.
inline constexpr double maximum_collision_diameter {1.0e-8};

/// Whether value is a molar mass in kg/mol.
template <std::floating_point Field>
bool is_molar_mass(const Field value)
{
  return value > static_cast<Field>(0) &&
    value < static_cast<Field>(maximum_molar_mass);
}

/// Sutherland's law, mu(T) = beta T^(3/2) / (T + S): rigid spheres whose weak
/// attraction enlarges the collision cross-section by 1 + S / T.
template <std::floating_point Field = double>
struct SutherlandViscosity
{
  Field coefficient_;  // beta, kg/(s m K^(1/2))
  Field temperature_;  // S, K

  /// \throws std::invalid_argument unless beta is positive, S is not negative
  ///   and both are finite.
  static SutherlandViscosity create(
    const Field coefficient,
    const Field sutherland_temperature)
  {
    const Field zero {static_cast<Field>(0)};
    if (!(coefficient > zero) || !std::isfinite(coefficient))
    {
      throw std::invalid_argument("Sutherland coefficient not positive");
    }
    if (!(sutherland_temperature >= zero) ||
      !std::isfinite(sutherland_temperature))
    {
      throw std::invalid_argument("Sutherland temperature negative");
    }
    return SutherlandViscosity {coefficient, sutherland_temperature};
  }

  /// beta = mu_r (T_r + S) / T_r^(3/2), from one measured viscosity.
  static SutherlandViscosity from_reference(
    const Field reference_viscosity,
    const Field reference_temperature,
    const Field sutherland_temperature)
  {
    if (!(reference_temperature > static_cast<Field>(0)) ||
      !std::isfinite(reference_temperature))
    {
      throw std::invalid_argument("reference temperature not positive");
    }
    return create(
      reference_viscosity * (reference_temperature + sutherland_temperature) /
        (reference_temperature * std::sqrt(reference_temperature)),
      sutherland_temperature);
  }

  /// Pa s.
  COSMOS_HOST_DEVICE Field dynamic_viscosity(const Field temperature) const
  {
    return coefficient_ * temperature * std::sqrt(temperature) /
      (temperature + temperature_);
  }
};

/// One vibrational mode of a molecule in a mixture.
template <std::floating_point Field = double>
struct VibrationalMode
{
  Field temperature;  // theta = h nu / k, K
  Field weight;       // mole fraction times degeneracy
};

/// One component of a mixture.
template <std::floating_point Field = double>
struct MixtureComponent
{
  Field mole_fraction;
  Field molar_mass;           // kg/mol
  Field heat_capacity_ratio;  // with vibration frozen
};

/// Einstein's function of theta / T: the heat capacity of a harmonic oscillator
/// over R, (y / sinh y)^2 with y = theta / (2 T). It tends to 1 when hot and to
/// 0 when cold.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field einstein_function(const Field reduced_temperature)
{
  const Field y {static_cast<Field>(0.5) * reduced_temperature};
  if (y == static_cast<Field>(0))
  {
    return static_cast<Field>(1);
  }
  const Field ratio {y / std::sinh(y)};
  return ratio * ratio;
}

/// p = rho R T / M, with c_v that may grow with temperature.
template <std::floating_point Field = double>
struct PerfectGas
{
  Field molar_gas_constant_;          // R, J/(mol K)
  Field avogadro_constant_;           // N_A, 1/mol
  Field molar_mass_;                  // M0 of the well-mixed gas, kg/mol
  Field frozen_heat_capacity_ratio_;  // gamma_0, no vibration
  SutherlandViscosity<Field> viscosity_;
  Field collision_diameter_;          // sigma, m
  int mode_count_;
  VibrationalMode<Field> modes_[maximum_vibrational_modes];

  /// \throws std::invalid_argument for a value out of range, most often one in
  ///   the wrong unit. The limits are named at the top of this file.
  static PerfectGas create(
    const Field molar_gas_constant,
    const Field avogadro_constant,
    const Field molar_mass,
    const Field heat_capacity_ratio,
    const SutherlandViscosity<Field>& viscosity,
    const Field collision_diameter)
  {
    const auto agrees = [](const Field value, const double today)
    {
      return std::abs(static_cast<double>(value) / today - 1.0) <
        constant_unit_tolerance;
    };
    if (!agrees(molar_gas_constant, Atmosphere::molar_gas_constant))
    {
      throw std::invalid_argument("molar gas constant not in J/(mol K)");
    }
    if (!agrees(avogadro_constant, Atmosphere::avogadro_constant))
    {
      throw std::invalid_argument("Avogadro constant not in 1/mol");
    }
    if (!is_molar_mass(molar_mass))
    {
      throw std::invalid_argument("molar mass not in (0, 1) kg/mol");
    }
    if (!is_heat_capacity_ratio(heat_capacity_ratio))
    {
      throw std::invalid_argument("heat-capacity ratio not above 1");
    }
    if (!(collision_diameter > static_cast<Field>(0) &&
      collision_diameter < static_cast<Field>(maximum_collision_diameter)))
    {
      throw std::invalid_argument("collision diameter not in (0, 1e-8) m");
    }
    // The viscosity is an aggregate, so check it again here.
    PerfectGas gas {};
    gas.molar_gas_constant_ = molar_gas_constant;
    gas.avogadro_constant_ = avogadro_constant;
    gas.molar_mass_ = molar_mass;
    gas.frozen_heat_capacity_ratio_ = heat_capacity_ratio;
    gas.viscosity_ = SutherlandViscosity<Field>::create(
      viscosity.coefficient_,
      viscosity.temperature_);
    gas.collision_diameter_ = collision_diameter;
    gas.mode_count_ = 0;
    return gas;
  }

  /// Moles and energies add: M = sum x_i M_i, c_v / R = sum x_i / (gamma_i - 1),
  /// gamma = 1 + R / c_v, with the fractions divided by their sum.
  static PerfectGas from_composition(
    const Field molar_gas_constant,
    const Field avogadro_constant,
    const std::span<const MixtureComponent<Field>> components,
    const SutherlandViscosity<Field>& viscosity,
    const Field collision_diameter)
  {
    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    Field total {zero};
    Field mass {zero};
    Field heat_capacity {zero};  // c_v / R
    for (const MixtureComponent<Field>& component : components)
    {
      if (!(component.mole_fraction >= zero) ||
        !std::isfinite(component.mole_fraction))
      {
        throw std::invalid_argument("mole fraction negative");
      }
      if (!is_molar_mass(component.molar_mass))
      {
        throw std::invalid_argument("component molar mass not in (0, 1) kg/mol");
      }
      if (!is_heat_capacity_ratio(component.heat_capacity_ratio))
      {
        throw std::invalid_argument("component heat-capacity ratio not above 1");
      }
      total += component.mole_fraction;
      mass += component.mole_fraction * component.molar_mass;
      heat_capacity +=
        component.mole_fraction / (component.heat_capacity_ratio - one);
    }
    if (!(std::abs(total - one) <
      static_cast<Field>(mole_fraction_sum_tolerance)))
    {
      throw std::invalid_argument("mole fractions do not add up to 1");
    }
    return create(
      molar_gas_constant,
      avogadro_constant,
      mass / total,
      one + total / heat_capacity,
      viscosity,
      collision_diameter);
  }

  /// The same gas with these modes and no others.
  PerfectGas with_vibrational_modes(
    const std::span<const VibrationalMode<Field>> modes) const
  {
    if (modes.size() > static_cast<std::size_t>(maximum_vibrational_modes))
    {
      throw std::invalid_argument("too many vibrational modes");
    }
    const Field zero {static_cast<Field>(0)};
    PerfectGas gas {*this};
    gas.mode_count_ = 0;
    for (const VibrationalMode<Field>& mode : modes)
    {
      if (!(mode.temperature > zero) || !std::isfinite(mode.temperature))
      {
        throw std::invalid_argument("vibrational temperature not positive");
      }
      if (!(mode.weight > zero) || !std::isfinite(mode.weight))
      {
        throw std::invalid_argument("vibrational weight not positive");
      }
      gas.modes_[gas.mode_count_] = mode;
      ++gas.mode_count_;
    }
    return gas;
  }

  COSMOS_HOST_DEVICE Field molar_gas_constant() const
  {
    return molar_gas_constant_;
  }

  /// Of the well-mixed gas. The methods below take the local value, which falls
  /// where species separate.
  COSMOS_HOST_DEVICE Field molar_mass() const
  {
    return molar_mass_;
  }

  /// gamma = 1 + R / c_v, c_v / R = 1 / (gamma_0 - 1) + sum_j w_j E(theta_j/T).
  COSMOS_HOST_DEVICE Field heat_capacity_ratio(const Field temperature) const
  {
    if (mode_count_ == 0)
    {
      return frozen_heat_capacity_ratio_;
    }
    const Field one {static_cast<Field>(1)};
    Field heat_capacity {one / (frozen_heat_capacity_ratio_ - one)};
    for (int j {0}; j < mode_count_; ++j)
    {
      heat_capacity += modes_[j].weight *
        einstein_function(modes_[j].temperature / temperature);
    }
    return one + one / heat_capacity;
  }

  /// kg/m^3.
  COSMOS_HOST_DEVICE Field density(
    const Field temperature,
    const Field pressure,
    const Field local_molar_mass) const
  {
    return pressure * local_molar_mass / (molar_gas_constant_ * temperature);
  }

  /// Pa.
  COSMOS_HOST_DEVICE Field pressure(
    const Field temperature,
    const Field density,
    const Field local_molar_mass) const
  {
    return density * molar_gas_constant_ * temperature / local_molar_mass;
  }

  /// sqrt((dp / drho)_s) = sqrt(gamma R T / M), m/s. The isentropic slope is
  /// local, so this also holds when gamma varies with temperature.
  COSMOS_HOST_DEVICE Field speed_of_sound(
    const Field temperature,
    const Field local_molar_mass) const
  {
    return std::sqrt(
      heat_capacity_ratio(temperature) * molar_gas_constant_ * temperature /
        local_molar_mass);
  }

  /// Pa s.
  COSMOS_HOST_DEVICE Field dynamic_viscosity(const Field temperature) const
  {
    return viscosity_.dynamic_viscosity(temperature);
  }

  /// lambda = R T / (sqrt(2) pi N_A sigma^2 p), m. Infinite in a vacuum.
  COSMOS_HOST_DEVICE Field mean_free_path(
    const Field temperature,
    const Field pressure) const
  {
    // The collision cross-section of one mole.
    const Field collision_area {
      std::numbers::pi_v<Field> * avogadro_constant_ * collision_diameter_ *
        collision_diameter_};
    // Two Maxwellian molecules pass each other sqrt(2) times faster, in the
    // mean, than one of them moves.
    return molar_gas_constant_ * temperature /
      (std::numbers::sqrt2_v<Field> * collision_area * pressure);
  }

  private:

    static bool is_heat_capacity_ratio(const Field value)
    {
      return value > static_cast<Field>(1) && std::isfinite(value);
    }
};

} // namespace Atmosphere

#endif // ATMOSPHERE_GAS_H
