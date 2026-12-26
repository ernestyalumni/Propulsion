//------------------------------------------------------------------------------
/// \file NasaPolynomial.h
/// \brief The nine-coefficient NASA polynomial of a species in its standard
///   state: heat capacity, enthalpy and entropy over the gas constant.
///
/// Derivation: documents/derivations/ChemicalEquilibrium.md, sections 2.1 and
/// 2.2; an equation number in parentheses is one of that note. Form of the
/// fits: McBride, Zehe and Gordon, NASA/TP-2002-211556, Eqs. 1-3 (p. 2).
/// Rust twin: cosmos_propulsion::liquid_engine::thermochemistry::
/// nasa_polynomial.
///
/// from_double and continued_from build the table on the host. The rest runs
/// inside a CUDA kernel.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_NASA_POLYNOMIAL_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_NASA_POLYNOMIAL_H

#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Thermochemistry
{

/// a1 to a7, then the constants of integration b1 and b2.
inline constexpr int COEFFICIENT_COUNT {9};

/// The standard-state functions of a species at one temperature.
template <std::floating_point Field = double>
struct StandardState
{
  Field heat_capacity; ///< cp/R
  Field enthalpy; ///< h/(R T), heat of formation included
  Field entropy; ///< s/R at the standard pressure

  COSMOS_HOST_DEVICE static StandardState zero()
  {
    return StandardState {
      static_cast<Field>(0), static_cast<Field>(0), static_cast<Field>(0)};
  }

  /// phi = mu/(R T) at the standard pressure = h/(R T) - s/R.
  COSMOS_HOST_DEVICE Field chemical_potential() const
  {
    return enthalpy - entropy;
  }

  /// This species less `multiple` of another one: a gas measured against the
  /// graphite its carbon could be, Eq. (4.21).
  COSMOS_HOST_DEVICE StandardState relative_to(
    const StandardState& other,
    const Field multiple) const
  {
    return StandardState {
      heat_capacity - multiple * other.heat_capacity,
      enthalpy - multiple * other.enthalpy,
      entropy - multiple * other.entropy};
  }
};

/// The functions of temperature in (2.1) to (2.3). They are the same for every
/// species, so a mixture computes them once.
template <std::floating_point Field = double>
struct TemperatureBasis
{
  Field temperature; ///< K
  Field logarithm; ///< ln T
  Field inverse; ///< 1/T
  Field square; ///< T^2, and so on
  Field cube;
  Field fourth_power;

  COSMOS_HOST_DEVICE static TemperatureBasis at(const Field temperature)
  {
    const Field square {temperature * temperature};
    return TemperatureBasis {
      temperature,
      std::log(temperature),
      static_cast<Field>(1) / temperature,
      square,
      square * temperature,
      square * square};
  }
};

/// One species over one interval of temperature.
template <std::floating_point Field = double>
struct NasaPolynomial
{
  Field coefficients[COEFFICIENT_COUNT];

  static NasaPolynomial from_double(
    const double (&coefficients)[COEFFICIENT_COUNT])
  {
    NasaPolynomial result {};
    for (int k {0}; k < COEFFICIENT_COUNT; ++k)
    {
      result.coefficients[k] = static_cast<Field>(coefficients[k]);
    }
    return result;
  }

  /// Eqs. (2.1) to (2.3).
  COSMOS_HOST_DEVICE StandardState<Field> standard_state(
    const TemperatureBasis<Field>& basis) const
  {
    const Field two {static_cast<Field>(2)};
    const Field three {static_cast<Field>(3)};
    const Field four {static_cast<Field>(4)};
    const Field five {static_cast<Field>(5)};
    const Field* const a {coefficients};
    const Field first {a[0] * basis.inverse * basis.inverse};
    const Field second {a[1] * basis.inverse};
    const Field fourth {a[3] * basis.temperature};
    const Field fifth {a[4] * basis.square};
    const Field sixth {a[5] * basis.cube};
    const Field seventh {a[6] * basis.fourth_power};
    return StandardState<Field> {
      first + second + a[2] + fourth + fifth + sixth + seventh,
      -first + second * basis.logarithm + a[2] + fourth / two +
        fifth / three + sixth / four + seventh / five +
        a[7] * basis.inverse,
      -first / two - second + a[2] * basis.logarithm + fourth +
        fifth / two + sixth / three + seventh / four + a[8]};
  }

  /// This fit with b1 and b2 shifted, so that enthalpy and entropy meet those
  /// of `lower` at the boundary, Eq. (2.4). The heat capacity is untouched.
  NasaPolynomial continued_from(
    const NasaPolynomial& lower,
    const Field boundary) const
  {
    const TemperatureBasis<Field> basis {
      TemperatureBasis<Field>::at(boundary)};
    const StandardState<Field> below {lower.standard_state(basis)};
    const StandardState<Field> above {standard_state(basis)};
    NasaPolynomial result {*this};
    result.coefficients[7] += boundary * (below.enthalpy - above.enthalpy);
    result.coefficients[8] += below.entropy - above.entropy;
    return result;
  }
};

// A kernel reads these.
static_assert(std::is_trivially_copyable_v<StandardState<double>>);
static_assert(std::is_trivially_copyable_v<TemperatureBasis<double>>);
static_assert(std::is_trivially_copyable_v<NasaPolynomial<double>>);
static_assert(std::is_trivially_copyable_v<NasaPolynomial<float>>);

} // namespace Thermochemistry
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_NASA_POLYNOMIAL_H
