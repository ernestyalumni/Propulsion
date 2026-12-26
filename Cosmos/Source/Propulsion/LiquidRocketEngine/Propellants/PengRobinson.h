//------------------------------------------------------------------------------
/// \file PengRobinson.h
/// \brief The cubic equation of state of Peng and Robinson with a constant
///   volume translation.
///
///   p = R T / (w - b) - a(T) / (w^2 + 2 b w - b^2),   w = v + c.
///
/// Three constants per fluid. Good for gases; in liquids and near the critical
/// point its errors are those of note section 13, which c cannot remove.
///
/// Derivation: documents/derivations/CryogenicPropellantProperties.md, section
/// 4. Rust twin: cosmos_propulsion::liquid_engine::propellants::peng_robinson.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_PENG_ROBINSON_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_PENG_ROBINSON_H

#include "Numerical/RootFinding/BracketedRoot.h"
#include "Propulsion/LiquidRocketEngine/Propellants/PropellantError.h"
#include "Propulsion/LiquidRocketEngine/Propellants/ResidualHelmholtz.h"
#include "Propulsion/SolidRocketMotor/CombustionProducts.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Propellants
{

using SolidRocketMotor::universal_gas_constant_si;

/// m(omega) = 0.37464 + 1.54226 omega - 0.26992 omega^2 (Peng and Robinson
/// 1976).
inline constexpr double acentric_coefficients[] {0.37464, 1.54226, -0.26992};

template <std::floating_point Field = double>
class PengRobinson
{
  public:

    /// \param critical_temperature K.
    /// \param critical_pressure Pa.
    /// \param acentric_factor -log10(p_sat(0.7 T_c) / p_c) - 1.
    /// \param translation c in m^3/mol.
    /// \throws PropellantError<Field>::InvalidConstant.
    PengRobinson(
      const Field critical_temperature,
      const Field critical_pressure,
      const Field acentric_factor,
      const Field translation
      ):
      critical_temperature_{critical_temperature},
      critical_pressure_{critical_pressure},
      acentric_factor_{acentric_factor},
      covolume_{},
      critical_attraction_{},
      attraction_slope_{},
      translation_{translation},
      critical_volume_ratio_{}
    {
      using Invalid = typename PropellantError<Field>::InvalidConstant;
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      if (!(critical_temperature > zero) ||
        !std::isfinite(critical_temperature))
      {
        throw Invalid {"critical temperature", critical_temperature};
      }
      if (!(critical_pressure > zero) || !std::isfinite(critical_pressure))
      {
        throw Invalid {"critical pressure", critical_pressure};
      }
      attraction_slope_ =
        static_cast<Field>(acentric_coefficients[0]) +
        static_cast<Field>(acentric_coefficients[1]) * acentric_factor +
        static_cast<Field>(acentric_coefficients[2]) * acentric_factor *
          acentric_factor;
      // The attraction has to fall with temperature.
      if (!(attraction_slope_ > zero) || !std::isfinite(attraction_slope_))
      {
        throw Invalid {"acentric factor", acentric_factor};
      }

      // The volume in units of b at which the first two derivatives of the
      // pressure vanish: the real root of x^3 - 3 x^2 - 3 x - 3 = 0.
      const Field four {static_cast<Field>(4)};
      const Field root_of_eight {std::sqrt(static_cast<Field>(8))};
      const Field x {
        one + std::cbrt(four + root_of_eight) +
        std::cbrt(four - root_of_eight)};
      const Field d {x * x + two * x - one};
      const Field s {two * (x + one) * (x - one) * (x - one)};
      const Field covolume_number {one / (x - one) - d / s};
      const Field attraction_number {d * d / s * covolume_number};
      const Field thermal {
        static_cast<Field>(universal_gas_constant_si) * critical_temperature};
      covolume_ = covolume_number * thermal / critical_pressure;
      critical_attraction_ =
        attraction_number * thermal * thermal / critical_pressure;
      critical_volume_ratio_ = x;
      // The volume v = w - c must stay positive for every w > b.
      if (!std::isfinite(translation) || !(translation < covolume_))
      {
        throw Invalid {"volume translation", translation};
      }
    }

    /// The equation whose liquid has the given density at one point.
    /// \throws PropellantError<Field>::InvalidConstant.
    static PengRobinson matching_liquid_density(
      const Field critical_temperature,
      const Field critical_pressure,
      const Field acentric_factor,
      const Field temperature,
      const Field pressure,
      const Field molar_density)
    {
      using Invalid = typename PropellantError<Field>::InvalidConstant;
      const Field zero {static_cast<Field>(0)};
      const PengRobinson untranslated {
        critical_temperature,
        critical_pressure,
        acentric_factor,
        zero};
      if (!(temperature > zero) || !std::isfinite(temperature))
      {
        throw Invalid {"temperature of the matched density", temperature};
      }
      if (!(pressure > zero) || !std::isfinite(pressure))
      {
        throw Invalid {"pressure of the matched density", pressure};
      }
      if (!(molar_density > zero) || !std::isfinite(molar_density))
      {
        throw Invalid {"matched molar density", molar_density};
      }
      const std::vector<Field> roots {
        untranslated.compressibility_roots(temperature, pressure)};
      if (roots.empty())
      {
        throw Invalid {"pressure of the matched density", pressure};
      }
      const Field volume {
        roots.front() * untranslated.gas_constant() * temperature / pressure};
      return PengRobinson {
        critical_temperature,
        critical_pressure,
        acentric_factor,
        volume - static_cast<Field>(1) / molar_density};
    }

    Field gas_constant() const
    {
      return static_cast<Field>(universal_gas_constant_si);
    }

    Field critical_temperature() const
    {
      return critical_temperature_;
    }

    Field critical_pressure() const
    {
      return critical_pressure_;
    }

    Field acentric_factor() const
    {
      return acentric_factor_;
    }

    /// c, m^3/mol.
    Field translation() const
    {
      return translation_;
    }

    ResidualProducts<Field> products(
      const Field temperature,
      const Field molar_density) const
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      // c, b and w = v + c times the density, so that the ideal gas is a state
      // like any other.
      const Field c {translation_ * molar_density};
      const Field b {covolume_ * molar_density};
      const Field w {one + c};
      const Field thermal {gas_constant() * temperature};
      const Attraction a {attraction(temperature)};
      const Field d {w * w + two * b * w - b * b};
      const Field q_lambda {
        a.value / (thermal * covolume_) * reduced_logarithm(b / w)};
      const Field k {one - a.first_slope};
      const Field pull {a.value * molar_density / (thermal * d)};
      const Field push {one / (w - b)};
      const Field first {(b - c) * push - pull};
      return ResidualProducts<Field> {
        -std::log(w - b) - q_lambda,
        first,
        push * push - one - two * pull * (w + b) / d - two * first,
        -k * q_lambda,
        -a.second_slope * q_lambda,
        -k * pull};
    }

    /// Pa.
    Field pressure(const Field temperature, const Field molar_density) const
    {
      return molar_density * gas_constant() * temperature *
        products(temperature, molar_density).compressibility_factor();
    }

    /// The compressibility factors p v / (R T) of the states at (T, p), in
    /// ascending order: one, or liquid, unstable and vapor. None if the
    /// pressure is so high that rounding hides the volume beyond b.
    std::vector<Field> compressibility_roots(
      const Field temperature,
      const Field pressure) const
    {
      std::vector<Field> roots {untranslated_roots(temperature, pressure)};
      const Field shift {
        translation_ * pressure / (gas_constant() * temperature)};
      for (Field& root : roots)
      {
        root -= shift;
      }
      return roots;
    }

    /// ln phi at a temperature and a molar density.
    Field fugacity_coefficient_logarithm(
      const Field temperature,
      const Field molar_density) const
    {
      return products(temperature, molar_density)
        .fugacity_coefficient_logarithm();
    }

    /// The pressure at which liquid and vapor have the same fugacity, Pa. It
    /// does not depend on the translation.
    /// \param temperature Up to saturation_limit() times the critical one.
    /// \throws PropellantError<Field>: InvalidArgument, DidNotConverge.
    Field vapor_pressure(const Field temperature) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field epsilon {std::numeric_limits<Field>::epsilon()};
      if (!(temperature > zero) ||
        !(temperature <= saturation_limit<Field>() * critical_temperature_))
      {
        throw typename PropellantError<Field>::InvalidArgument {
          "saturation temperature",
          temperature};
      }
      try
      {
        const auto [low, high] = spinodal_pressures(temperature);
        // Inward, so that rounding leaves three roots.
        const Field inward {static_cast<Field>(spinodal_margin) * epsilon};
        const Field top {std::log(high * (one - inward))};
        const auto difference = [this, temperature](const Field log_pressure)
        {
          return fugacity_difference(temperature, std::exp(log_pressure));
        };
        Field bottom {top - one};
        if (low > zero)
        {
          bottom = std::max(bottom, std::log(low * (one + inward)));
        }
        // Below the liquid spinodal only the vapor is left, so this ends even
        // if rounding hides the sign at the spinodal itself.
        int steps {0};
        while (!(difference(bottom) >= zero))
        {
          if (++steps > bracket_steps)
          {
            throw typename PropellantError<Field>::DidNotConverge {
              "vapor pressure of the cubic"};
          }
          bottom -= one;
        }
        return std::exp(Numerical::RootFinding::brent_root<Field>(
          difference,
          bottom,
          top,
          zero,
          root_iterations));
      }
      catch (const typename PropellantError<Field>::DidNotConverge&)
      {
        throw;
      }
      catch (const std::exception& error)
      {
        throw typename PropellantError<Field>::DidNotConverge {error.what()};
      }
    }

    /// Molar densities of the liquid and of the vapor in equilibrium.
    std::pair<Field, Field> saturated_molar_densities(
      const Field temperature) const
    {
      const Field pressure {vapor_pressure(temperature)};
      const std::vector<Field> roots {
        compressibility_roots(temperature, pressure)};
      if (roots.size() < 3)
      {
        throw typename PropellantError<Field>::DidNotConverge {
          "saturated densities of the cubic"};
      }
      const Field ideal {pressure / (gas_constant() * temperature)};
      return {ideal / roots.front(), ideal / roots.back()};
    }

    /// The critical density: there the pressure rises with temperature, so
    /// below T_c it is below p_c.
    Field dense_side_molar_density(const Field) const
    {
      return static_cast<Field>(1) /
        (critical_volume_ratio_ * covolume_ - translation_);
    }

    Field highest_molar_density() const
    {
      return static_cast<Field>(1) / (covolume_ - translation_);
    }

  private:

    /// Machine epsilons by which the spinodal pressures are moved inward.
    static constexpr double spinodal_margin {8.0};

    /// How close the volume of a spinodal search gets to b, relative.
    static constexpr double covolume_margin {1.0e-6};

    /// The volume outside the vapor spinodal is 2 a / (R T) plus this many b.
    static constexpr double outer_volume {10.0};

    static constexpr int bracket_steps {400};
    static constexpr int root_iterations {400};
    /// Newton steps on each root of the cubic. The root of a cold liquid is
    /// 1e-5, and single precision starts with an error of a tenth of it; every
    /// step squares the error.
    static constexpr int polishing_steps {5};

    /// a(T) and its logarithmic slopes.
    struct Attraction
    {
      Field value; ///< Pa m^6/mol^2
      Field first_slope; ///< T a' / a
      Field second_slope; ///< T^2 a'' / a
    };

    Attraction attraction(const Field temperature) const
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field m {attraction_slope_};
      const Field root {std::sqrt(temperature / critical_temperature_)};
      const Field bracket {one + m * (one - root)};
      // With r = sqrt(T / T_c): T a' = -a_c m bracket r and
      // T^2 a'' = a_c m (1 + m) r / 2.
      return Attraction {
        critical_attraction_ * bracket * bracket,
        -m * root / bracket,
        m * (one + m) * root / (two * bracket * bracket)};
    }

    /// Lambda / (2 sqrt(2)), which times a / (b R T) is Q Lambda.
    /// \param filling b over the untranslated volume.
    static Field reduced_logarithm(const Field filling)
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field root {std::numbers::sqrt2_v<Field>};
      return std::log(
        (one + (one + root) * filling) / (one + (one - root) * filling)) /
        (two * root);
    }

    /// The roots z = p w / (R T) above B of the untranslated cubic, ascending.
    std::vector<Field> untranslated_roots(
      const Field temperature,
      const Field pressure) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field three {static_cast<Field>(3)};
      const Field thermal {gas_constant() * temperature};
      const Field a {
        attraction(temperature).value * pressure / (thermal * thermal)};
      const Field b {covolume_ * pressure / thermal};
      // z^3 + c2 z^2 + c1 z + c0 = 0
      const Field c2 {b - one};
      const Field c1 {a - three * b * b - two * b};
      const Field c0 {-(a * b - b * b - b * b * b)};
      const Field shift {-c2 / three};
      // y^3 + P y + W = 0 with z = y + shift.
      const Field p {c1 - c2 * c2 / three};
      const Field w {
        two * c2 * c2 * c2 / static_cast<Field>(27) - c2 * c1 / three + c0};
      const Field discriminant {
        w * w / static_cast<Field>(4) + p * p * p / static_cast<Field>(27)};

      std::vector<Field> roots {};
      if (discriminant > zero)
      {
        // The cube root in which the two terms have the same sign, first.
        const Field root {std::sqrt(discriminant)};
        const Field first {
          std::cbrt(w > zero ? -w / two - root : -w / two + root)};
        roots.push_back(first - p / (three * first) + shift);
      }
      else if (p < zero)
      {
        const Field radius {two * std::sqrt(-p / three)};
        const Field cosine {
          three * w / (two * p) * std::sqrt(-three / p)};
        const Field angle {std::acos(std::clamp(cosine, -one, one))};
        for (int k {0}; k < 3; ++k)
        {
          const Field turn {
            two * std::numbers::pi_v<Field> * static_cast<Field>(k)};
          roots.push_back(
            radius * std::cos((angle + turn) / three) + shift);
        }
      }
      else
      {
        roots.push_back(shift);
      }

      for (Field& z : roots)
      {
        for (int i {0}; i < polishing_steps; ++i)
        {
          const Field value {((z + c2) * z + c1) * z + c0};
          const Field slope {(three * z + two * c2) * z + c1};
          if (slope != zero)
          {
            z -= value / slope;
          }
        }
      }
      std::sort(roots.begin(), roots.end());
      std::erase_if(
        roots,
        [b](const Field z)
        {
          return !(z > b);
        });
      return roots;
    }

    /// Pressure at an untranslated molar volume, Pa.
    Field pressure_at_volume(const Field temperature, const Field w) const
    {
      const Field b {covolume_};
      return gas_constant() * temperature / (w - b) -
        attraction(temperature).value /
          (w * w + static_cast<Field>(2) * b * w - b * b);
    }

    /// The pressures at the minimum and the maximum of the isotherm.
    std::pair<Field, Field> spinodal_pressures(const Field temperature) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field b {covolume_};
      const Field thermal {gas_constant() * temperature};
      const Field a {attraction(temperature).value};
      // b^2 dp/dw / (R T), of order one.
      const auto slope = [a, b, thermal, one, two](const Field w)
      {
        const Field d {w * w + two * b * w - b * b};
        const Field gap {(w - b) / b};
        return two * a * (w + b) * b * b / (thermal * d * d) -
          one / (gap * gap);
      };
      const Field middle {critical_volume_ratio_ * b};
      const Field inner {b * (one + static_cast<Field>(covolume_margin))};
      const Field outer {
        two * a / thermal + static_cast<Field>(outer_volume) * b};
      const Field liquid {Numerical::RootFinding::brent_root<Field>(
        slope,
        inner,
        middle,
        zero,
        root_iterations)};
      const Field vapor {Numerical::RootFinding::brent_root<Field>(
        slope,
        middle,
        outer,
        zero,
        root_iterations)};
      return {
        pressure_at_volume(temperature, liquid),
        pressure_at_volume(temperature, vapor)};
    }

    /// ln phi of the liquid minus that of the vapor. It falls with pressure.
    Field fugacity_difference(
      const Field temperature,
      const Field pressure) const
    {
      const Field one {static_cast<Field>(1)};
      const std::vector<Field> roots {
        untranslated_roots(temperature, pressure)};
      const Field thermal {gas_constant() * temperature};
      const Field volume_unit {thermal / pressure};
      if (roots.size() < 3)
      {
        // Rounding at a spinodal: the phase that is left decides.
        const Field w {
          roots.empty() ? covolume_ : roots.front() * volume_unit};
        return w > critical_volume_ratio_ * covolume_ ? one : -one;
      }
      const Field b {covolume_ / volume_unit};
      const Field a {attraction(temperature).value};
      const auto log_phi = [this, a, b, thermal, one](
        const Field z)
      {
        return z - one - std::log(z - b) -
          a / (thermal * covolume_) * reduced_logarithm(b / z);
      };
      return log_phi(roots.front()) - log_phi(roots.back());
    }

    Field critical_temperature_;
    Field critical_pressure_;
    Field acentric_factor_;
    Field covolume_; ///< b, m^3/mol
    /// The attraction at the critical temperature, Pa m^6/mol^2
    Field critical_attraction_;
    Field attraction_slope_; ///< m
    /// c, m^3/mol: added to the volume before the cubic is evaluated
    Field translation_;
    /// Critical volume of the untranslated equation over the covolume
    Field critical_volume_ratio_;
};

} // namespace Propellants
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_PENG_ROBINSON_H
