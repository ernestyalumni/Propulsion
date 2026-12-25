//------------------------------------------------------------------------------
/// \file Performance.h
/// \brief Thrust coefficient, characteristic velocity and specific impulse of
///   a nozzle in quasi-one-dimensional isentropic flow.
///
/// Derivation: documents/derivations/NozzlePerformance.md, section 2; an
/// equation number in parentheses is one of that note. Thrust coefficient:
/// Sutton 9e Eq. 3-30 (p. 62) = Humble Eq. 3.129 (p. 112). Characteristic
/// velocity: Sutton Eq. 3-32 (p. 63). The area-Mach relation, its supersonic
/// root, the flow function and the critical pressure ratio come from
/// Propulsion/SolidRocketMotor.
/// Rust twin: cosmos_propulsion::liquid_engine::nozzle::performance.
///
/// Every thrust here is a coefficient, thrust over p_c A_t. What
/// `engine_output` calls is host/device; NozzleExpansion is for design and
/// host only.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_NOZZLE_PERFORMANCE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_NOZZLE_PERFORMANCE_H

#include "Propulsion/SolidRocketMotor/CombustionProducts.h"
#include "Propulsion/SolidRocketMotor/CompressibleFlow.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <stdexcept>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Nozzle
{

/// g_0 in m/s^2, exact by definition (Sutton 9e Appendix 1, p. 743).
inline constexpr double standard_gravity {9.80665};

/// M(pi), the Mach number at which the static pressure is this fraction of the
/// stagnation pressure, Eq. (2.1).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field mach_number_at_pressure_ratio(
  const Field pressure_ratio,
  const Field heat_capacity_ratio)
{
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field gamma_minus_one {heat_capacity_ratio - one};
  return std::sqrt(two / gamma_minus_one *
    (std::pow(pressure_ratio, -gamma_minus_one / heat_capacity_ratio) - one));
}

/// C_m = gamma M^2 pi epsilon, the ideal momentum flux through a section at
/// Mach number M over p_c A_t, Eq. (2.3).
template <std::floating_point Field>
Field momentum_thrust_coefficient(
  const Field mach_number,
  const Field heat_capacity_ratio)
{
  return heat_capacity_ratio * mach_number * mach_number *
    SolidRocketMotor::static_to_stagnation_pressure_ratio(
      mach_number,
      heat_capacity_ratio) *
    SolidRocketMotor::area_ratio_at_mach(mach_number, heat_capacity_ratio);
}

/// C_v = (1 + gamma M^2) pi epsilon, the ideal thrust in vacuum over p_c A_t of
/// a nozzle that ends at Mach number M, Eq. (2.4).
template <std::floating_point Field>
Field vacuum_thrust_coefficient(
  const Field mach_number,
  const Field heat_capacity_ratio)
{
  return (static_cast<Field>(1) +
      heat_capacity_ratio * mach_number * mach_number) *
    SolidRocketMotor::static_to_stagnation_pressure_ratio(
      mach_number,
      heat_capacity_ratio) *
    SolidRocketMotor::area_ratio_at_mach(mach_number, heat_capacity_ratio);
}

/// X = v_t^2 / (R T_0) of a throat at ambient pressure, Eq. (2.9). Held at zero
/// where the power rounds above one; a NaN passes through.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field unchoked_throat_velocity_squared(
  const Field ambient_pressure_ratio,
  const Field heat_capacity_ratio)
{
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field gamma_minus_one {heat_capacity_ratio - one};
  const Field velocity_squared {
    two * heat_capacity_ratio / gamma_minus_one *
      (one - std::pow(
        ambient_pressure_ratio,
        gamma_minus_one / heat_capacity_ratio))};
  return velocity_squared < static_cast<Field>(0) ?
    static_cast<Field>(0) :
    velocity_squared;
}

/// Mass flow over p_c A_t / c* when the throat is not choked, pi* < r <= 1,
/// Eq. (2.10): one at r = pi*, zero at r = 1.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field unchoked_mass_flow_fraction(
  const Field ambient_pressure_ratio,
  const Field heat_capacity_ratio)
{
  return std::pow(
      ambient_pressure_ratio,
      static_cast<Field>(1) / heat_capacity_ratio) *
    std::sqrt(unchoked_throat_velocity_squared(
      ambient_pressure_ratio,
      heat_capacity_ratio)) /
    SolidRocketMotor::flow_function(heat_capacity_ratio);
}

/// Ideal thrust over p_c A_t when the throat is not choked, pi* < r <= 1,
/// Eq. (2.11): the jet leaves the wall at the throat, at ambient pressure.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field unchoked_thrust_coefficient(
  const Field ambient_pressure_ratio,
  const Field heat_capacity_ratio)
{
  return std::pow(
      ambient_pressure_ratio,
      static_cast<Field>(1) / heat_capacity_ratio) *
    unchoked_throat_velocity_squared(
      ambient_pressure_ratio,
      heat_capacity_ratio);
}

/// c* = sqrt(R T_0) / Gamma in m/s, R in J/(kg K) and T_0 in K.
template <std::floating_point Field>
Field characteristic_velocity(
  const Field specific_gas_constant,
  const Field stagnation_temperature,
  const Field heat_capacity_ratio)
{
  return std::sqrt(specific_gas_constant * stagnation_temperature) /
    SolidRocketMotor::flow_function(heat_capacity_ratio);
}

/// I_sp = C_F c* / g_0 in s.
template <std::floating_point Field>
Field specific_impulse(
  const Field thrust_coefficient,
  const Field characteristic_velocity)
{
  return thrust_coefficient * characteristic_velocity /
    static_cast<Field>(standard_gravity);
}

/// The ideal supersonic expansion of a perfect gas to one area ratio.
template <std::floating_point Field = double>
class NozzleExpansion
{
  public:

    /// Solves the area-Mach relation for M_e. Throws std::invalid_argument
    /// unless gamma > 1 and epsilon >= 1, both finite.
    NozzleExpansion(
      const Field expansion_ratio,
      const Field heat_capacity_ratio
      ):
      // A braced list is evaluated in order: the checks come before the root.
      NozzleExpansion{
        required_expansion_ratio(expansion_ratio),
        required_heat_capacity_ratio(heat_capacity_ratio),
        SolidRocketMotor::supersonic_exit_mach(
          expansion_ratio,
          heat_capacity_ratio)}
    {}

    /// The expansion that ends at ambient pressure, which gives the most thrust
    /// at this r = p_a / p_c (section 2.4). No root is needed. Throws unless
    /// 0 < r <= pi*.
    static NozzleExpansion matched_to_ambient(
      const Field ambient_pressure_ratio,
      const Field heat_capacity_ratio)
    {
      required_heat_capacity_ratio(heat_capacity_ratio);
      if (!(ambient_pressure_ratio > static_cast<Field>(0)) ||
        !(ambient_pressure_ratio <=
          SolidRocketMotor::critical_pressure_ratio(heat_capacity_ratio)))
      {
        throw std::invalid_argument(
          "no supersonic expansion ends at this pressure ratio");
      }
      // At r = pi* both are one, and rounding can give a little less.
      const Field exit_mach_number {at_least_one(mach_number_at_pressure_ratio(
        ambient_pressure_ratio,
        heat_capacity_ratio))};
      return NozzleExpansion{
        at_least_one(SolidRocketMotor::area_ratio_at_mach(
          exit_mach_number,
          heat_capacity_ratio)),
        heat_capacity_ratio,
        exit_mach_number,
        ambient_pressure_ratio};
    }

    Field expansion_ratio() const
    {
      return expansion_ratio_;
    }

    Field heat_capacity_ratio() const
    {
      return heat_capacity_ratio_;
    }

    Field exit_mach_number() const
    {
      return exit_mach_number_;
    }

    /// p_e / p_c.
    Field exit_pressure_ratio() const
    {
      return exit_pressure_ratio_;
    }

    /// C_m, ideal.
    Field momentum_thrust_coefficient() const
    {
      return Nozzle::momentum_thrust_coefficient(
        exit_mach_number_,
        heat_capacity_ratio_);
    }

    /// C_v, ideal.
    Field vacuum_thrust_coefficient() const
    {
      return Nozzle::vacuum_thrust_coefficient(
        exit_mach_number_,
        heat_capacity_ratio_);
    }

    /// C_F = lambda C_m + (pi_e - r) epsilon of the nozzle flowing full.
    Field thrust_coefficient(
      const Field momentum_factor,
      const Field ambient_pressure_ratio) const
    {
      return momentum_factor * momentum_thrust_coefficient() +
        (exit_pressure_ratio_ - ambient_pressure_ratio) * expansion_ratio_;
    }

    /// eta = (lambda C_m + pi_e epsilon) / C_v, delivered over ideal thrust
    /// coefficient in vacuum.
    Field efficiency_from_momentum_factor(const Field momentum_factor) const
    {
      return thrust_coefficient(momentum_factor, static_cast<Field>(0)) /
        vacuum_thrust_coefficient();
    }

    /// lambda = (eta C_v - pi_e epsilon) / C_m, Eq. (6.1): every loss is
    /// charged to the momentum and none to the exit pressure.
    Field momentum_factor_from_efficiency(
      const Field thrust_coefficient_efficiency) const
    {
      return (thrust_coefficient_efficiency * vacuum_thrust_coefficient() -
          exit_pressure_ratio_ * expansion_ratio_) /
        momentum_thrust_coefficient();
    }

  private:

    NozzleExpansion(
      const Field expansion_ratio,
      const Field heat_capacity_ratio,
      const Field exit_mach_number
      ):
      NozzleExpansion{
        expansion_ratio,
        heat_capacity_ratio,
        exit_mach_number,
        SolidRocketMotor::static_to_stagnation_pressure_ratio(
          exit_mach_number,
          heat_capacity_ratio)}
    {}

    NozzleExpansion(
      const Field expansion_ratio,
      const Field heat_capacity_ratio,
      const Field exit_mach_number,
      const Field exit_pressure_ratio
      ):
      expansion_ratio_{expansion_ratio},
      heat_capacity_ratio_{heat_capacity_ratio},
      exit_mach_number_{exit_mach_number},
      exit_pressure_ratio_{exit_pressure_ratio}
    {}

    static Field at_least_one(const Field value)
    {
      return value > static_cast<Field>(1) ? value : static_cast<Field>(1);
    }

    /// Written so that a NaN fails.
    static Field required_expansion_ratio(const Field expansion_ratio)
    {
      if (!(expansion_ratio >= static_cast<Field>(1)) ||
        !std::isfinite(expansion_ratio))
      {
        throw std::invalid_argument(
          "the expansion ratio must be finite and at least one");
      }
      return expansion_ratio;
    }

    static Field required_heat_capacity_ratio(const Field heat_capacity_ratio)
    {
      if (!(heat_capacity_ratio > static_cast<Field>(1)) ||
        !std::isfinite(heat_capacity_ratio))
      {
        throw std::invalid_argument(
          "the ratio of specific heats must be finite and above one");
      }
      return heat_capacity_ratio;
    }

    Field expansion_ratio_;
    Field heat_capacity_ratio_;
    Field exit_mach_number_;
    Field exit_pressure_ratio_;
};

} // namespace Nozzle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_NOZZLE_PERFORMANCE_H
