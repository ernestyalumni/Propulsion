//------------------------------------------------------------------------------
/// \file CompressedLiquid.h
/// \brief A liquid whose density is measured as a function of temperature and
///   pressure: RP-1.
///
/// g(T, p) = g_0(T) + integral of v dp is the potential in these variables,
/// with v the equation of Tait and g_0 from the heat capacity at a low
/// pressure. Every property is a derivative of g.
///
/// Derivation: documents/derivations/CryogenicPropellantProperties.md, section
/// 11. Rust twin:
/// cosmos_propulsion::liquid_engine::propellants::compressed_liquid.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_COMPRESSED_LIQUID_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_COMPRESSED_LIQUID_H

#include "Numerical/RootFinding/BracketedRoot.h"
#include "Propulsion/LiquidRocketEngine/Propellants/FluidState.h"
#include "Propulsion/LiquidRocketEngine/Propellants/PropellantError.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Transport.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <stdexcept>
#include <string>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Propellants
{

template <std::floating_point Field = double>
struct CompressedLiquidConstants
{
  /// beta_4 of the density at the reference pressure, kg/m^3.
  Field density_scale;
  /// beta_5, between 0 and 1.
  Field density_base;
  /// beta_6, K: above every temperature of the range.
  Field density_temperature;
  /// beta_7, between 0 and 1.
  Field density_exponent;
  /// C of the equation of Tait.
  Field tait_factor;
  /// The coefficients of B(T) in powers of the temperature, Pa, Pa/K, Pa/K^2.
  std::array<Field, 3> tait_pressure;
  /// p_0, Pa: where density and heat capacity are given.
  Field reference_pressure;
  /// The coefficients of the heat capacity at the reference pressure in powers
  /// of the temperature, J/(kg K) and J/(kg K^2).
  std::array<Field, 2> heat_capacity;
  /// K: enthalpy and entropy are zero here at the reference pressure.
  Field datum_temperature;
  /// A and B of the vapor pressure exp(A - B / T) in Pa, B in K.
  std::array<Field, 2> vapor_pressure;
  /// Lowest and highest temperature and highest pressure.
  FluidLimits<Field> limits;
};

template <std::floating_point Field = double>
class CompressedLiquid
{
  public:

    /// \throws PropellantError<Field>::InvalidConstant, also if at a corner of
    ///   the range the density is not positive or the liquid not stable
    ///   (c_v <= 0).
    explicit CompressedLiquid(
      const CompressedLiquidConstants<Field>& constants
      ):
      constants_{constants}
    {
      using Invalid = typename PropellantError<Field>::InvalidConstant;
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const auto positive = [zero](const Field value, const char* const name)
      {
        if (!(value > zero) || !std::isfinite(value))
        {
          throw Invalid {name, value};
        }
      };
      const auto finite = [](const Field value, const char* const name)
      {
        if (!std::isfinite(value))
        {
          throw Invalid {name, value};
        }
      };
      const auto fraction = [zero, one](
        const Field value,
        const char* const name)
      {
        if (!(value > zero) || !(value < one))
        {
          throw Invalid {name, value};
        }
      };
      const CompressedLiquidConstants<Field>& c {constants_};
      const FluidLimits<Field>& limits {c.limits};
      positive(c.density_scale, "density scale");
      fraction(c.density_base, "density base");
      fraction(c.density_exponent, "density exponent");
      positive(c.tait_factor, "Tait factor");
      positive(c.reference_pressure, "reference pressure");
      positive(c.datum_temperature, "datum temperature");
      finite(c.vapor_pressure[0], "vapor pressure constant");
      positive(c.vapor_pressure[1], "vapor pressure temperature");
      for (const Field coefficient : c.tait_pressure)
      {
        finite(coefficient, "Tait pressure");
      }
      for (const Field coefficient : c.heat_capacity)
      {
        finite(coefficient, "heat capacity");
      }
      positive(limits.lowest_temperature, "lowest temperature");
      if (!(limits.highest_temperature > limits.lowest_temperature) ||
        !std::isfinite(limits.highest_temperature))
      {
        throw Invalid {"highest temperature", limits.highest_temperature};
      }
      if (!(c.density_temperature > limits.highest_temperature) ||
        !std::isfinite(c.density_temperature))
      {
        throw Invalid {"density temperature", c.density_temperature};
      }
      positive(limits.highest_pressure, "highest pressure");
      check_over_range();
    }

    CompressedLiquidConstants<Field> constants() const
    {
      return constants_;
    }

    /// The liquid at a temperature and a pressure.
    /// \throws PropellantError<Field>: InvalidArgument, TemperatureOutOfRange,
    ///   PressureOutOfRange, BelowVaporPressure.
    FluidState<Field> state(const Field temperature, const Field pressure) const
    {
      check_temperature(temperature);
      check_pressure(pressure);
      const Field boiling {boiling_pressure(temperature)};
      if (pressure < boiling)
      {
        throw typename Error::BelowVaporPressure {pressure, boiling};
      }
      return evaluate(temperature, pressure);
    }

    /// The state at an enthalpy in J/kg and a pressure.
    EquilibriumState<Field> state_at_enthalpy(
      const Field specific_enthalpy,
      const Field pressure) const
    {
      return EquilibriumState<Field> {find(
        specific_enthalpy,
        pressure,
        &FluidState<Field>::specific_enthalpy)};
    }

    /// The state at an entropy in J/(kg K) and a pressure.
    EquilibriumState<Field> state_at_entropy(
      const Field specific_entropy,
      const Field pressure) const
    {
      return EquilibriumState<Field> {find(
        specific_entropy,
        pressure,
        &FluidState<Field>::specific_entropy)};
    }

    /// h(s, p), J/kg.
    Field isentropic_enthalpy(
      const Field specific_entropy,
      const Field pressure) const
    {
      return find(
        specific_entropy,
        pressure,
        &FluidState<Field>::specific_entropy).specific_enthalpy;
    }

    /// The pressure at which liquid of this temperature boils, Pa.
    Field vapor_pressure(const Field temperature) const
    {
      check_temperature(temperature);
      return boiling_pressure(temperature);
    }

    /// Viscosity and conductivity of a state of this liquid (note 12.5).
    TransportProperties<Field> transport_properties(
      const FluidState<Field>& state) const
    {
      return TransportProperties<Field> {
        rocket_propellant_1_viscosity(
          state.temperature,
          state.pressure,
          static_cast<Field>(1) / reference_volume(state.temperature).value,
          constants_.reference_pressure),
        rocket_propellant_1_conductivity(state.temperature, state.pressure)};
    }

  private:

    using Error = PropellantError<Field>;

    /// Tolerance of a temperature over the highest one.
    static constexpr double temperature_tolerance {1.0e-12};
    static constexpr int root_iterations {400};

    /// A function of the temperature with two derivatives.
    struct Curve
    {
      Field value;
      Field first;
      Field second;
    };

    /// nu = 1 / rho_0(T), m^3/kg.
    Curve reference_volume(const Field temperature) const
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field beta {constants_.density_exponent};
      const Field scale {constants_.density_temperature};
      const Field log_base {std::log(constants_.density_base)};
      const Field x {one - temperature / scale};
      const Field value {
        std::exp((one + std::pow(x, beta)) * log_base) /
          constants_.density_scale};
      // d ln nu / dT and its derivative.
      const Field phi {-log_base * beta / scale * std::pow(x, beta - one)};
      const Field phi_slope {
        log_base * beta * (beta - one) * std::pow(x, beta - two) /
          (scale * scale)};
      return Curve {value, value * phi, value * (phi * phi + phi_slope)};
    }

    /// B(T), Pa.
    Curve tait_pressure(const Field temperature) const
    {
      const Field two {static_cast<Field>(2)};
      const std::array<Field, 3>& b {constants_.tait_pressure};
      return Curve {
        b[0] + (b[1] + b[2] * temperature) * temperature,
        b[1] + two * b[2] * temperature,
        two * b[2]};
    }

    Field reference_heat_capacity(const Field temperature) const
    {
      return constants_.heat_capacity[0] +
        constants_.heat_capacity[1] * temperature;
    }

    Field boiling_pressure(const Field temperature) const
    {
      return std::exp(
        constants_.vapor_pressure[0] -
          constants_.vapor_pressure[1] / temperature);
    }

    void check_over_range() const
    {
      using Invalid = typename Error::InvalidConstant;
      const Field zero {static_cast<Field>(0)};
      const FluidLimits<Field>& limits {constants_.limits};
      const Field ends[] {
        limits.lowest_temperature,
        limits.highest_temperature};
      for (const Field temperature : ends)
      {
        const Field heat {reference_heat_capacity(temperature)};
        if (!(heat > zero))
        {
          throw Invalid {"heat capacity", heat};
        }
      }
      // A parabola is least at an end or at its vertex.
      const std::array<Field, 3>& b {constants_.tait_pressure};
      Field least {std::min(
        tait_pressure(ends[0]).value,
        tait_pressure(ends[1]).value)};
      if (b[2] > zero)
      {
        const Field vertex {
          std::clamp(-b[1] / (static_cast<Field>(2) * b[2]), ends[0], ends[1])};
        least = std::min(least, tait_pressure(vertex).value);
      }
      if (!(least > zero))
      {
        throw Invalid {"Tait pressure", least};
      }
      for (const Field temperature : ends)
      {
        for (const Field pressure :
          {constants_.reference_pressure, limits.highest_pressure})
        {
          const FluidState<Field> corner {evaluate(temperature, pressure)};
          if (!(corner.density > zero) || !std::isfinite(corner.density))
          {
            throw Invalid {
              "density at a corner of the range",
              corner.density};
          }
          if (!(corner.isochoric_heat_capacity > zero))
          {
            throw Invalid {
              "isochoric heat capacity at a corner of the range",
              corner.isochoric_heat_capacity};
          }
        }
      }
    }

    void check_temperature(const Field temperature) const
    {
      const FluidLimits<Field>& limits {constants_.limits};
      if (!(temperature >= limits.lowest_temperature) ||
        !(temperature <= limits.highest_temperature))
      {
        throw typename Error::TemperatureOutOfRange {
          temperature,
          limits.lowest_temperature,
          limits.highest_temperature};
      }
    }

    void check_pressure(const Field pressure) const
    {
      if (!(pressure > static_cast<Field>(0)))
      {
        throw typename Error::InvalidArgument {"pressure", pressure};
      }
      if (pressure > constants_.limits.highest_pressure)
      {
        throw typename Error::PressureOutOfRange {
          pressure,
          constants_.limits.highest_pressure};
      }
    }

    /// The derivatives of g(T, p), note 11.2.
    FluidState<Field> evaluate(
      const Field temperature,
      const Field pressure) const
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field t {temperature};
      const Field c {constants_.tait_factor};
      const Curve nu {reference_volume(t)};
      const Curve b {tait_pressure(t)};
      const Field rise {pressure - constants_.reference_pressure};
      const Field p {pressure + b.value};
      const Field p_0 {constants_.reference_pressure + b.value};
      // ln(p / p_0), accurate for a small rise.
      const Field l {std::log1p(rise / p_0)};

      // W = nu I is the integral of v dp from the reference pressure.
      const Field i {(one + c) * rise - c * p * l};
      const Field i_b {-c * (l - rise / p_0)};
      const Field i_bb {-c * rise * rise / (p * p_0 * p_0)};
      const Field w {nu.value * i};
      const Field w_t {nu.first * i + nu.value * i_b * b.first};
      const Field w_tt {
        nu.second * i + two * nu.first * i_b * b.first +
        nu.value * (i_bb * b.first * b.first + i_b * b.second)};

      const Field shrink {one - c * l};
      const Field v {nu.value * shrink};
      const Field v_p {-nu.value * c / p};
      const Field v_t {
        nu.first * shrink + nu.value * c * b.first * rise / (p * p_0)};

      const Field datum {constants_.datum_temperature};
      const std::array<Field, 2>& heat {constants_.heat_capacity};
      const Field h_0 {
        (heat[0] + heat[1] / two * (t + datum)) * (t - datum)};
      const Field s_0 {
        heat[0] * std::log(t / datum) + heat[1] * (t - datum)};

      const Field enthalpy {h_0 + w - t * w_t};
      const Field isobaric {reference_heat_capacity(t) - t * w_tt};
      const Field isochoric {isobaric + t * v_t * v_t / v_p};
      const Field density_slope {-v * v / v_p};
      return FluidState<Field> {
        Phase::Liquid,
        t,
        pressure,
        one / v,
        enthalpy - pressure * v,
        enthalpy,
        s_0 - w_t,
        isochoric,
        isobaric,
        std::sqrt(isobaric / isochoric * density_slope),
        density_slope,
        -v_t / v_p};
    }

    FluidState<Field> find(
      const Field target,
      const Field pressure,
      Field FluidState<Field>::* const property) const
    {
      check_pressure(pressure);
      const FluidLimits<Field>& limits {constants_.limits};
      const Field coldest {limits.lowest_temperature};
      // Above exp(A) nothing boils.
      const Field reciprocal {
        constants_.vapor_pressure[0] - std::log(pressure)};
      const Field hottest {
        reciprocal > static_cast<Field>(0) ?
          std::min(
            limits.highest_temperature,
            constants_.vapor_pressure[1] / reciprocal) :
          limits.highest_temperature};
      if (!(hottest > coldest))
      {
        throw typename Error::BelowVaporPressure {
          pressure,
          boiling_pressure(coldest)};
      }
      const Field lowest {evaluate(coldest, pressure).*property};
      const Field highest {evaluate(hottest, pressure).*property};
      if (!(target >= lowest) || !(target <= highest))
      {
        throw typename Error::OutOfReach {target, lowest, highest};
      }
      try
      {
        const Field temperature {Numerical::RootFinding::brent_root<Field>(
          [this, pressure, property, target](const Field t)
          {
            return evaluate(t, pressure).*property - target;
          },
          coldest,
          hottest,
          static_cast<Field>(temperature_tolerance) *
            limits.highest_temperature,
          root_iterations)};
        return evaluate(temperature, pressure);
      }
      catch (const std::exception& error)
      {
        throw typename Error::DidNotConverge {error.what()};
      }
    }

    CompressedLiquidConstants<Field> constants_;
};

} // namespace Propellants
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_COMPRESSED_LIQUID_H
