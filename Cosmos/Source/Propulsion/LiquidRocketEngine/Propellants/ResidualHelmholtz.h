//------------------------------------------------------------------------------
/// \file ResidualHelmholtz.h
/// \brief What intermolecular forces add to the Helmholtz energy of a gas,
///   and the published reference equations for it.
///
/// With D = rho d/drho at constant T and H = -T d/dT at constant rho, six
/// numbers of the residual function A = a^r / (R T) carry every property:
///   A, D A, D (D - 1) A, H A, H (H - 1) A, D H A.
/// The operators are logarithmic, so the reducing constants drop out and one
/// set of formulas serves every equation of state.
///
/// Derivation: documents/derivations/CryogenicPropellantProperties.md, sections
/// 2, 5 and 6. Rust twin:
/// cosmos_propulsion::liquid_engine::propellants::residual_helmholtz.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_RESIDUAL_HELMHOLTZ_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_RESIDUAL_HELMHOLTZ_H

#include "Numerical/LinearAlgebra/DenseMatrix.h"
#include "Numerical/RootFinding/NewtonSystem.h"
#include "Propulsion/LiquidRocketEngine/Propellants/PropellantError.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Propellants
{

/// The six numbers. Heat capacities are over R, energies over R T.
template <std::floating_point Field = double>
struct ResidualProducts
{
  Field value; ///< A
  Field density; ///< D A
  Field density_density; ///< D (D - 1) A
  Field temperature; ///< H A
  Field temperature_temperature; ///< H (H - 1) A
  Field density_temperature; ///< D H A

  static ResidualProducts zero()
  {
    const Field nothing {static_cast<Field>(0)};
    return ResidualProducts {
      nothing,
      nothing,
      nothing,
      nothing,
      nothing,
      nothing};
  }

  /// Z = p / (rho R T).
  Field compressibility_factor() const
  {
    return static_cast<Field>(1) + density;
  }

  /// dp/drho at constant T, over R T.
  Field pressure_density_slope() const
  {
    return static_cast<Field>(1) + static_cast<Field>(2) * density +
      density_density;
  }

  /// dp/dT at constant rho, over rho R.
  Field pressure_temperature_slope() const
  {
    return static_cast<Field>(1) + density - density_temperature;
  }

  /// ln phi.
  Field fugacity_coefficient_logarithm() const
  {
    return value + density - std::log(compressibility_factor());
  }

  /// (h - h_ideal) / (R T) at the same T and p.
  Field enthalpy_departure() const
  {
    return temperature + density;
  }

  /// (s - s_ideal) / R at the same T and p.
  Field entropy_departure() const
  {
    return enthalpy_departure() - fugacity_coefficient_logarithm();
  }

  /// (c_v - c_v_ideal) / R.
  Field isochoric_heat_capacity_departure() const
  {
    return -temperature_temperature;
  }

  /// (c_p - c_p_ideal) / R.
  Field isobaric_heat_capacity_departure() const
  {
    const Field slope {pressure_temperature_slope()};
    return slope * slope / pressure_density_slope() - static_cast<Field>(1) -
      temperature_temperature;
  }
};

/// An equation of state as HelmholtzFluid uses it. Densities are molar.
template <typename Model, typename Field>
concept ResidualHelmholtz = std::floating_point<Field> &&
  requires(const Model& model, const Field x)
{
  /// J/(mol K), the one this equation was fitted with.
  { model.gas_constant() } -> std::same_as<Field>;
  { model.critical_temperature() } -> std::same_as<Field>;
  { model.critical_pressure() } -> std::same_as<Field>;
  /// At a temperature and a molar density, zero for the ideal gas.
  { model.products(x, x) } -> std::same_as<ResidualProducts<Field>>;
  { model.pressure(x, x) } -> std::same_as<Field>;
  /// Liquid and vapor in equilibrium, at a temperature up to
  /// saturation_limit() times the critical one.
  { model.saturated_molar_densities(x) }
    -> std::same_as<std::pair<Field, Field>>;
  /// Below the critical temperature: less than the density of every liquid at
  /// or above the critical pressure; above it the pressure passes the critical
  /// one only once (note 7).
  { model.dense_side_molar_density(x) } -> std::same_as<Field>;
  /// Where the pressure becomes infinite, or infinity.
  { model.highest_molar_density() } -> std::same_as<Field>;
};

/// Least gap 1 - T/T_c at which the phases are told apart. A choice: 0.003 K
/// for hydrogen, 0.019 K for methane (note 6).
inline constexpr double saturation_gap {1.0e-4};

/// The gap in multiples of eps^(2/3): the pressure loop between the phases is
/// as deep as the gap to the power 3/2, and rounding must not hide it.
inline constexpr double saturation_gap_rounding {200.0};

/// T_s / T_c, the highest temperature of the saturation line used here.
template <std::floating_point Field = double>
Field saturation_limit()
{
  const Field epsilon {std::numeric_limits<Field>::epsilon()};
  const Field two_thirds {static_cast<Field>(2) / static_cast<Field>(3)};
  const Field gap {std::max(
    static_cast<Field>(saturation_gap),
    static_cast<Field>(saturation_gap_rounding) *
      std::pow(epsilon, two_thirds))};
  return static_cast<Field>(1) - gap;
}

/// n delta^d tau^t exp(-delta^l), without the exponential if l = 0.
template <std::floating_point Field = double>
struct PowerTerm
{
  Field coefficient; ///< n
  Field density_exponent; ///< d
  Field temperature_exponent; ///< t
  unsigned int exponential_order; ///< l
};

/// n delta^d tau^t exp(-eta (delta - epsilon)^2 - beta (tau - gamma)^2).
template <std::floating_point Field = double>
struct GaussianTerm
{
  Field coefficient; ///< n
  Field density_exponent; ///< d
  Field temperature_exponent; ///< t
  Field density_narrowness; ///< eta, not negative
  Field density_center; ///< epsilon
  Field temperature_narrowness; ///< beta, not negative
  Field temperature_center; ///< gamma
};

/// First guesses of the saturated densities, with theta = 1 - T/T_c.
template <std::floating_point Field = double>
struct SaturationGuess
{
  /// Liquid density over the critical one is 1 + sum m theta^q.
  std::vector<std::pair<Field, Field>> liquid;
  /// The logarithm of the vapor density over the critical one is
  /// (T_c / T) sum m theta^q.
  std::vector<std::pair<Field, Field>> vapor;
};

namespace Details
{

/// x^n by repeated multiplication.
template <std::floating_point Field>
Field integer_power(const Field x, const unsigned int n)
{
  Field result {static_cast<Field>(1)};
  for (unsigned int i {0}; i < n; ++i)
  {
    result *= x;
  }
  return result;
}

/// sum m x^q over pairs (m, q).
template <std::floating_point Field>
Field sum_of_powers(
  const std::vector<std::pair<Field, Field>>& pairs,
  const Field x)
{
  Field sum {static_cast<Field>(0)};
  for (const auto& [factor, exponent] : pairs)
  {
    sum += factor * std::pow(x, exponent);
  }
  return sum;
}

} // namespace Details

/// A reference equation: a sum of PowerTerm and GaussianTerm.
template <std::floating_point Field = double>
class MultiparameterResidual
{
  public:

    /// \param critical_molar_density mol/m^3.
    /// \param gas_constant J/(mol K), the one the equation was fitted with.
    /// \throws PropellantError<Field>::InvalidConstant.
    MultiparameterResidual(
      const Field critical_temperature,
      const Field critical_pressure,
      const Field critical_molar_density,
      const Field gas_constant,
      std::vector<PowerTerm<Field>> power_terms,
      std::vector<GaussianTerm<Field>> gaussian_terms,
      SaturationGuess<Field> guess
      ):
      critical_temperature_{critical_temperature},
      critical_pressure_{critical_pressure},
      critical_molar_density_{critical_molar_density},
      gas_constant_{gas_constant},
      power_terms_{std::move(power_terms)},
      gaussian_terms_{std::move(gaussian_terms)},
      guess_{std::move(guess)}
    {
      require_positive(critical_temperature, "critical temperature");
      require_positive(critical_pressure, "critical pressure");
      require_positive(critical_molar_density, "critical molar density");
      require_positive(gas_constant, "gas constant");
      // A term with a negative density exponent is infinite in the ideal gas.
      for (const PowerTerm<Field>& term : power_terms_)
      {
        require_finite(term.coefficient, "coefficient of a power term");
        require_not_negative(term.density_exponent, "density exponent");
        require_finite(term.temperature_exponent, "temperature exponent");
      }
      for (const GaussianTerm<Field>& term : gaussian_terms_)
      {
        require_finite(term.coefficient, "coefficient of a Gaussian term");
        require_not_negative(term.density_exponent, "density exponent");
        require_finite(term.temperature_exponent, "temperature exponent");
        require_not_negative(term.density_narrowness, "density narrowness");
        require_finite(term.density_center, "density center");
        require_not_negative(
          term.temperature_narrowness,
          "temperature narrowness");
        require_finite(term.temperature_center, "temperature center");
      }
      check_guess(guess_.liquid);
      check_guess(guess_.vapor);
    }

    Field gas_constant() const
    {
      return gas_constant_;
    }

    Field critical_temperature() const
    {
      return critical_temperature_;
    }

    Field critical_pressure() const
    {
      return critical_pressure_;
    }

    /// mol/m^3.
    Field critical_molar_density() const
    {
      return critical_molar_density_;
    }

    ResidualProducts<Field> products(
      const Field temperature,
      const Field molar_density) const
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field delta {molar_density / critical_molar_density_};
      const Field tau {critical_temperature_ / temperature};
      const Field log_delta {std::log(delta)};
      const Field log_tau {std::log(tau)};
      // ln(delta^d), also at zero density, where delta^0 is one
      const auto log_density_power = [log_delta](const Field exponent)
      {
        const Field zero {static_cast<Field>(0)};
        return exponent > zero ? exponent * log_delta : zero;
      };
      ResidualProducts<Field> sum {ResidualProducts<Field>::zero()};
      for (const PowerTerm<Field>& term : power_terms_)
      {
        const Field t {term.temperature_exponent};
        const Field order {static_cast<Field>(term.exponential_order)};
        // delta^l, which is absent and not 1 where l = 0.
        const Field raised {
          term.exponential_order == 0 ?
            static_cast<Field>(0) :
            Details::integer_power(delta, term.exponential_order)};
        const Field f {
          term.coefficient *
            std::exp(
              log_density_power(term.density_exponent) + t * log_tau -
              raised)};
        const Field e {term.density_exponent - order * raised};
        sum.value += f;
        sum.density += e * f;
        sum.density_density += (e * (e - one) - order * order * raised) * f;
        sum.temperature += t * f;
        sum.temperature_temperature += t * (t - one) * f;
        sum.density_temperature += t * e * f;
      }
      for (const GaussianTerm<Field>& term : gaussian_terms_)
      {
        const Field d {term.density_exponent};
        const Field t {term.temperature_exponent};
        const Field from_density {delta - term.density_center};
        const Field from_temperature {tau - term.temperature_center};
        const Field eta {term.density_narrowness};
        const Field beta {term.temperature_narrowness};
        const Field f {
          term.coefficient *
            std::exp(
              log_density_power(d) + t * log_tau -
              eta * from_density * from_density -
              beta * from_temperature * from_temperature)};
        const Field e {d - two * eta * delta * from_density};
        const Field g {t - two * beta * tau * from_temperature};
        sum.value += f;
        sum.density += e * f;
        sum.density_density +=
          (e * e - d - two * eta * delta * delta) * f;
        sum.temperature += g * f;
        sum.temperature_temperature +=
          (g * g - t - two * beta * tau * tau) * f;
        sum.density_temperature += e * g * f;
      }
      return sum;
    }

    /// Pa.
    Field pressure(const Field temperature, const Field molar_density) const
    {
      return molar_density * gas_constant_ * temperature *
        products(temperature, molar_density).compressibility_factor();
    }

    /// mol/m^3, within 0.8 percent of the saturated liquid below T_c.
    Field liquid_density_guess(const Field temperature) const
    {
      const Field one {static_cast<Field>(1)};
      const Field theta {one - temperature / critical_temperature_};
      return critical_molar_density_ *
        (one + Details::sum_of_powers(guess_.liquid, theta));
    }

    /// mol/m^3, within 0.8 percent of the saturated vapor below T_c.
    Field vapor_density_guess(const Field temperature) const
    {
      const Field one {static_cast<Field>(1)};
      const Field theta {one - temperature / critical_temperature_};
      return critical_molar_density_ * std::exp(
        critical_temperature_ / temperature *
          Details::sum_of_powers(guess_.vapor, theta));
    }

    /// Equal pressure and equal Gibbs energy, by Newton's method (note 6).
    /// \return The molar densities of the liquid and of the vapor.
    /// \throws PropellantError<Field>::DidNotConverge.
    std::pair<Field, Field> saturated_molar_densities(
      const Field temperature) const
    {
      using Matrix = Numerical::LinearAlgebra::DenseMatrix<Field>;
      using Numerical::RootFinding::NewtonScales;
      using Numerical::RootFinding::NewtonSettings;
      using Numerical::RootFinding::NewtonSolution;
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field scale {critical_molar_density_};

      // J = p / (rho_c R T), K = the Gibbs energy that depends on density, and
      // the slope of J.
      struct Side
      {
        Field reduced_pressure;
        Field reduced_gibbs_energy;
        Field slope;
      };
      const auto side = [this, temperature, scale](const Field delta)
      {
        const ResidualProducts<Field> a {products(temperature, delta * scale)};
        return Side {
          delta * a.compressibility_factor(),
          a.value + a.density + std::log(delta),
          a.pressure_density_slope()};
      };
      const auto residual = [&side, zero](const std::vector<Field>& x)
      {
        if (!(x[0] > zero) || !(x[1] > zero))
        {
          const Field nothing {std::numeric_limits<Field>::quiet_NaN()};
          return std::vector<Field> {nothing, nothing};
        }
        const Side liquid {side(x[0])};
        const Side vapor {side(x[1])};
        return std::vector<Field> {
          liquid.reduced_pressure - vapor.reduced_pressure,
          liquid.reduced_gibbs_energy - vapor.reduced_gibbs_energy};
      };
      const auto jacobian = [&side](const std::vector<Field>& x)
      {
        const Field liquid {side(x[0]).slope};
        const Field vapor {side(x[1]).slope};
        return Matrix::from_rows(
          {{liquid, -vapor}, {liquid / x[0], -vapor / x[1]}});
      };

      const std::vector<Field> initial {
        liquid_density_guess(temperature) / scale,
        vapor_density_guess(temperature) / scale};
      try
      {
        const NewtonSolution<Field> solution {
          Numerical::RootFinding::solve_system_with_jacobian(
            residual,
            jacobian,
            initial,
            NewtonScales<Field> {initial, {one, one}},
            NewtonSettings<Field>::to_working_precision(
              saturation_iterations))};
        // Equal densities also solve the equations.
        if (solution.unknowns[0] > one && solution.unknowns[1] < one)
        {
          return {solution.unknowns[0] * scale, solution.unknowns[1] * scale};
        }
      }
      catch (const std::exception& error)
      {
        throw typename PropellantError<Field>::DidNotConverge {error.what()};
      }
      throw typename PropellantError<Field>::DidNotConverge {
        "the two phases are the same"};
    }

    /// Just inside the two-phase region, where the pressure is below that of
    /// saturation (note 7).
    Field dense_side_molar_density(const Field temperature) const
    {
      return static_cast<Field>(dense_side_fraction) *
        liquid_density_guess(temperature);
    }

    Field highest_molar_density() const
    {
      return std::numeric_limits<Field>::infinity();
    }

  private:

    using Invalid = typename PropellantError<Field>::InvalidConstant;

    /// A choice: Newton's method needs fewer than ten.
    static constexpr int saturation_iterations {60};

    /// Below 1 by more than the error of the first guess.
    static constexpr double dense_side_fraction {0.98};

    static void require_finite(const Field value, const char* const name)
    {
      if (!std::isfinite(value))
      {
        throw Invalid {name, value};
      }
    }

    static void require_positive(const Field value, const char* const name)
    {
      if (!(value > static_cast<Field>(0)) || !std::isfinite(value))
      {
        throw Invalid {name, value};
      }
    }

    static void require_not_negative(const Field value, const char* const name)
    {
      if (!(value >= static_cast<Field>(0)) || !std::isfinite(value))
      {
        throw Invalid {name, value};
      }
    }

    static void check_guess(const std::vector<std::pair<Field, Field>>& pairs)
    {
      for (const auto& [factor, exponent] : pairs)
      {
        require_finite(factor, "factor of a saturation guess");
        require_positive(exponent, "exponent of a saturation guess");
      }
    }

    Field critical_temperature_;
    Field critical_pressure_;
    Field critical_molar_density_;
    Field gas_constant_;
    std::vector<PowerTerm<Field>> power_terms_;
    std::vector<GaussianTerm<Field>> gaussian_terms_;
    SaturationGuess<Field> guess_;
};

} // namespace Propellants
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_RESIDUAL_HELMHOLTZ_H
